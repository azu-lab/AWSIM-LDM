#include "ldm-link.h"

#include "control-channel.h"

#include "ns3/abort.h"
#include "ns3/inet-socket-address.h"
#include "ns3/packet.h"
#include "ns3/simulator.h"
#include "ns3/udp-socket-factory.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>

namespace simldm
{

namespace
{

constexpr uint16_t kLdmPort = 4000;

struct SegmentHeader
{
    uint64_t msgId;
    int64_t txTimeNs;
    uint32_t sender;
    uint32_t index;
    uint32_t count;
};

double
Distance2d(const ns3::Vector& a, const ns3::Vector& b)
{
    return std::hypot(a.x - b.x, a.y - b.y);
}

}

double
Percentile(std::vector<double> values, double q)
{
    if (values.empty())
    {
        return NAN;
    }
    std::sort(values.begin(), values.end());
    auto rank = static_cast<size_t>(std::ceil(q * values.size()));
    return values[std::clamp<size_t>(rank, 1, values.size()) - 1];
}

LdmLink::LdmLink(const Endpoints& endpoints, uint32_t segmentBytes, const std::string& outDir)
    : m_endpoints(endpoints),
      m_segmentBytes(segmentBytes),
      m_senderCounts(endpoints.senders.size()),
      m_txLog(outDir + "/ns3_tx.csv",
              "msg_id,seg,n_seg,seg_bytes,msg_bytes,n_objects,sim_us,wall_us,cmd_wall_us,"
              "anchor_x,anchor_y,anchor_z,ego_x,ego_y,ego_z,dist2d_m,dist3d_m,sender,jitter_us"),
      m_rxLog(outDir + "/ns3_rx.csv",
              "msg_id,seg,n_seg,sim_us,wall_us,seg_delay_us,complete,ego_x,ego_y,ego_z,"
              "dist2d_m,dist3d_m,sender")
{
    NS_ABORT_MSG_IF(m_segmentBytes < sizeof(SegmentHeader),
                    "segmentBytes must hold the " << sizeof(SegmentHeader) << "-byte header");
    NS_ABORT_MSG_IF(m_endpoints.senders.empty() ||
                        m_endpoints.senders.size() != m_endpoints.anchors.size(),
                    "every sender needs an anchor");
    m_egoMobility = m_endpoints.ego->GetObject<ns3::ConstantVelocityMobilityModel>();
    NS_ABORT_MSG_IF(!m_egoMobility, "the ego node needs a ConstantVelocityMobilityModel");

    for (const auto& sender : m_endpoints.senders)
    {
        auto socket = ns3::Socket::CreateSocket(sender, ns3::UdpSocketFactory::GetTypeId());
        if (m_endpoints.broadcast)
        {
            socket->SetAllowBroadcast(true);
            socket->Connect(ns3::InetSocketAddress(ns3::Ipv4Address::GetBroadcast(), kLdmPort));
        }
        else
        {
            socket->Connect(ns3::InetSocketAddress(m_endpoints.destination, kLdmPort));
        }
        m_txSockets.push_back(socket);
    }
    m_rxSocket = ns3::Socket::CreateSocket(m_endpoints.ego, ns3::UdpSocketFactory::GetTypeId());
    m_rxSocket->Bind(ns3::InetSocketAddress(ns3::Ipv4Address::GetAny(), kLdmPort));
    m_rxSocket->SetRecvCallback(ns3::MakeCallback(&LdmLink::Receive, this));
}

void
LdmLink::SetDeliveredCallback(DeliveredCallback callback)
{
    m_delivered = std::move(callback);
}

void
LdmLink::SetTxJitter(ns3::Time maxJitter, ns3::Ptr<ns3::UniformRandomVariable> draw)
{
    m_maxJitter = maxJitter;
    m_jitter = draw;
}

void
LdmLink::Transmit(uint64_t msgId, uint32_t sender, uint32_t bytes, uint32_t nObjects, int64_t cmdWallUs)
{
    uint32_t count = (bytes + m_segmentBytes - 1) / m_segmentBytes;
    auto [entry, inserted] = m_reassembly.try_emplace(Key{sender, msgId});
    if (!inserted)
    {
        ++m_duplicateTx;
        std::cerr << "sim-ldm-link: TX " << msgId << " from sender " << sender << " again, ignored"
                  << std::endl;
        return;
    }
    entry->second.received.assign(count, false);
    ++m_messagesSent;
    ++m_senderCounts[sender].messagesSent;

    int64_t cmdNs = ns3::Simulator::Now().GetNanoSeconds();
    if (m_maxJitter.IsStrictlyPositive())
    {
        ns3::Simulator::Schedule(ns3::NanoSeconds(m_jitter->GetInteger(0, m_maxJitter.GetNanoSeconds())),
                                 &LdmLink::Send,
                                 this,
                                 msgId,
                                 sender,
                                 bytes,
                                 nObjects,
                                 cmdWallUs,
                                 cmdNs);
        return;
    }
    Send(msgId, sender, bytes, nObjects, cmdWallUs, cmdNs);
}

void
LdmLink::Send(uint64_t msgId, uint32_t sender, uint32_t bytes, uint32_t nObjects, int64_t cmdWallUs, int64_t cmdNs)
{
    uint32_t count = (bytes + m_segmentBytes - 1) / m_segmentBytes;
    int64_t nowNs = ns3::Simulator::Now().GetNanoSeconds();
    ns3::Vector anchor = m_endpoints.anchors[sender]->GetPosition();
    ns3::Vector ego = m_egoMobility->GetPosition();
    uint32_t remaining = bytes;
    for (uint32_t index = 0; index < count; ++index)
    {
        uint32_t size = std::min(m_segmentBytes, remaining);
        remaining -= size;
        std::vector<uint8_t> payload(std::max<size_t>(size, sizeof(SegmentHeader)), 0);
        SegmentHeader header{msgId, cmdNs, sender, index, count};
        std::memcpy(payload.data(), &header, sizeof(header));
        m_txSockets[sender]->Send(ns3::Create<ns3::Packet>(payload.data(), payload.size()));
        ++m_segmentsSent;
        m_txLog.Row(msgId,
                    index,
                    count,
                    payload.size(),
                    bytes,
                    nObjects,
                    nowNs / 1000,
                    WallMicros(),
                    cmdWallUs,
                    anchor.x,
                    anchor.y,
                    anchor.z,
                    ego.x,
                    ego.y,
                    ego.z,
                    Distance2d(anchor, ego),
                    ns3::CalculateDistance(anchor, ego),
                    sender,
                    (nowNs - cmdNs) / 1000);
    }
}

void
LdmLink::SetEgoKinematics(const ns3::Vector& position, const ns3::Vector& velocity)
{
    m_egoMobility->SetPosition(position);
    m_egoMobility->SetVelocity(velocity);
}

void
LdmLink::Receive(ns3::Ptr<ns3::Socket> socket)
{
    while (ns3::Ptr<ns3::Packet> packet = socket->Recv())
    {
        if (packet->GetSize() < sizeof(SegmentHeader))
        {
            continue;
        }
        SegmentHeader header{};
        packet->CopyData(reinterpret_cast<uint8_t*>(&header), sizeof(header));
        if (header.sender >= m_endpoints.senders.size())
        {
            continue;
        }
        Reassembly& r = m_reassembly[Key{header.sender, header.msgId}];
        if (r.received.empty())
        {
            r.received.assign(header.count, false);
        }
        if (header.index >= r.received.size() || r.received[header.index])
        {
            continue;
        }
        r.received[header.index] = true;
        ++r.count;
        ++m_segmentsReceived;

        int64_t delayUs = (ns3::Simulator::Now().GetNanoSeconds() - header.txTimeNs) / 1000;
        bool complete = r.count == header.count;
        ns3::Vector anchor = m_endpoints.anchors[header.sender]->GetPosition();
        ns3::Vector ego = m_egoMobility->GetPosition();
        m_rxLog.Row(header.msgId,
                    header.index,
                    header.count,
                    ns3::Simulator::Now().GetMicroSeconds(),
                    WallMicros(),
                    delayUs,
                    complete ? 1 : 0,
                    ego.x,
                    ego.y,
                    ego.z,
                    Distance2d(anchor, ego),
                    ns3::CalculateDistance(anchor, ego),
                    header.sender);
        if (complete && !r.complete)
        {
            r.complete = true;
            m_airUs.push_back(delayUs);
            m_senderCounts[header.sender].airUs.push_back(delayUs);
            if (m_delivered)
            {
                m_delivered(header.msgId, header.sender, delayUs, header.count);
            }
        }
    }
}

nlohmann::json
LdmLink::Summary() const
{
    auto ratio = [](uint64_t part, uint64_t whole) {
        return whole == 0 ? nlohmann::json(nullptr) : nlohmann::json(double(part) / whole);
    };
    auto value = [](double v) { return std::isnan(v) ? nlohmann::json(nullptr) : nlohmann::json(v); };
    auto percentiles = [&value](const std::vector<int64_t>& us) {
        std::vector<double> air(us.begin(), us.end());
        return nlohmann::json{{"p50", value(Percentile(air, 0.50))},
                              {"p95", value(Percentile(air, 0.95))},
                              {"p99", value(Percentile(air, 0.99))},
                              {"max", value(Percentile(air, 1.0))}};
    };
    nlohmann::json senders = nlohmann::json::array();
    for (uint32_t i = 0; i < m_senderCounts.size(); ++i)
    {
        const SenderCounts& c = m_senderCounts[i];
        senders.push_back({{"sender", i},
                           {"messages_sent", c.messagesSent},
                           {"messages_delivered", c.airUs.size()},
                           {"delivery_ratio", ratio(c.airUs.size(), c.messagesSent)},
                           {"air_us", percentiles(c.airUs)}});
    }
    return {
        {"messages_sent", m_messagesSent},
        {"messages_delivered", m_airUs.size()},
        {"delivery_ratio", ratio(m_airUs.size(), m_messagesSent)},
        {"duplicate_tx", m_duplicateTx},
        {"segments_sent", m_segmentsSent},
        {"segments_received", m_segmentsReceived},
        {"segment_delivery_ratio", ratio(m_segmentsReceived, m_segmentsSent)},
        {"air_us", percentiles(m_airUs)},
        {"senders", senders},
    };
}

void
LdmLink::Close()
{
    m_txLog.Close();
    m_rxLog.Close();
}

}
