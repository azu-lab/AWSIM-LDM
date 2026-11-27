#ifndef SIM_LDM_LINK_LDM_LINK_H
#define SIM_LDM_LINK_LDM_LINK_H

#include "csv-log.h"

#include "ns3/constant-velocity-mobility-model.h"
#include "ns3/ipv4-address.h"
#include "ns3/node.h"
#include "ns3/nstime.h"
#include "ns3/random-variable-stream.h"
#include "ns3/socket.h"

#include <cstdint>
#include <functional>
#include <map>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

namespace simldm
{

class LdmLink
{
  public:
    struct Endpoints
    {
        std::vector<ns3::Ptr<ns3::Node>> senders;
        ns3::Ptr<ns3::Node> ego;
        std::vector<ns3::Ptr<ns3::MobilityModel>> anchors;
        ns3::Ipv4Address destination;
        bool broadcast{false};
    };

    using DeliveredCallback = std::function<void(uint64_t, uint32_t, int64_t, uint32_t)>;

    LdmLink(const Endpoints& endpoints, uint32_t segmentBytes, const std::string& outDir);

    void SetDeliveredCallback(DeliveredCallback callback);

    void SetTxJitter(ns3::Time maxJitter, ns3::Ptr<ns3::UniformRandomVariable> draw);

    uint32_t SenderCount() const
    {
        return m_endpoints.senders.size();
    }

    ns3::Ptr<ns3::Node> Sender(uint32_t sender) const
    {
        return m_endpoints.senders.at(sender);
    }

    void Transmit(uint64_t msgId, uint32_t sender, uint32_t bytes, uint32_t nObjects, int64_t cmdWallUs);

    void SetEgoKinematics(const ns3::Vector& position, const ns3::Vector& velocity);

    nlohmann::json Summary() const;
    void Close();

  private:
    using Key = std::pair<uint32_t, uint64_t>;

    struct Reassembly
    {
        std::vector<bool> received;
        uint32_t count{0};
        bool complete{false};
    };

    struct SenderCounts
    {
        uint64_t messagesSent{0};
        std::vector<int64_t> airUs;
    };

    void Receive(ns3::Ptr<ns3::Socket> socket);
    void Send(uint64_t msgId, uint32_t sender, uint32_t bytes, uint32_t nObjects, int64_t cmdWallUs, int64_t cmdNs);

    Endpoints m_endpoints;
    uint32_t m_segmentBytes;
    ns3::Ptr<ns3::ConstantVelocityMobilityModel> m_egoMobility;
    std::vector<ns3::Ptr<ns3::Socket>> m_txSockets;
    ns3::Ptr<ns3::Socket> m_rxSocket;
    DeliveredCallback m_delivered;
    ns3::Time m_maxJitter;
    ns3::Ptr<ns3::UniformRandomVariable> m_jitter;
    std::map<Key, Reassembly> m_reassembly;
    std::vector<SenderCounts> m_senderCounts;
    std::vector<int64_t> m_airUs;
    uint64_t m_messagesSent{0};
    uint64_t m_duplicateTx{0};
    uint64_t m_segmentsSent{0};
    uint64_t m_segmentsReceived{0};
    CsvLog m_txLog;
    CsvLog m_rxLog;
};

double Percentile(std::vector<double> values, double q);

}

#endif
