#include "cell-common.h"

#include "background-traffic.h"

#include "ns3/abort.h"
#include "ns3/config.h"
#include "ns3/boolean.h"
#include "ns3/nstime.h"
#include "ns3/uinteger.h"
#include "ns3/constant-velocity-mobility-model.h"
#include "ns3/inet-socket-address.h"
#include "ns3/mobility-helper.h"
#include "ns3/packet.h"
#include "ns3/simulator.h"
#include "ns3/udp-socket-factory.h"

namespace simldm
{

void
SetCellDefaults()
{
    using namespace ns3;
    Config::SetDefault("ns3::NrRlcUm::MaxTxBufferSize", UintegerValue(999999999));
    Config::SetDefault("ns3::LteRlcUm::MaxTxBufferSize", UintegerValue(999999999));
    Config::SetDefault("ns3::NrUePhy::EnableRlfDetection", BooleanValue(false));
    Config::SetDefault("ns3::LteUePhy::EnableRlfDetection", BooleanValue(false));
    Config::SetDefault("ns3::ThreeGppChannelModel::UpdatePeriod", TimeValue(MilliSeconds(100)));
}

void
InstallCellMobility(ns3::Ptr<ns3::Node> bs,
                    ns3::Ptr<ns3::Node> ego,
                    const ns3::NodeContainer& background,
                    const Scenario& s)
{
    using namespace ns3;
    MobilityHelper fixed;
    fixed.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    fixed.Install(bs);
    fixed.Install(background);
    MobilityHelper moving;
    moving.SetMobilityModel("ns3::ConstantVelocityMobilityModel");
    moving.Install(ego);
    bs->GetObject<MobilityModel>()->SetPosition(s.bs);
    auto egoMobility = ego->GetObject<ConstantVelocityMobilityModel>();
    egoMobility->SetPosition(s.egoPosition);
    egoMobility->SetVelocity(s.egoVelocity);
    for (uint32_t i = 0; i < background.GetN(); ++i)
    {
        background.Get(i)->GetObject<MobilityModel>()->SetPosition(s.background[i]);
    }
}

AttachTracker::AttachTracker(uint32_t nUes)
    : m_nUes(nUes)
{
}

void
AttachTracker::OnDrbCreated(uint64_t imsi, uint16_t, uint16_t, uint8_t)
{
    if (!m_attached.insert(imsi).second || m_attached.size() < m_nUes)
    {
        return;
    }
    m_attachedSimUs = ns3::Simulator::Now().GetMicroSeconds();
    if (m_onAllAttached)
    {
        m_onAllAttached();
    }
    Fire();
}

void
AttachTracker::WhenReady(std::function<void()> ready)
{
    m_ready = std::move(ready);
    if (m_attachedSimUs >= 0)
    {
        Fire();
    }
}

void
AttachTracker::SetOnAllAttached(std::function<void()> onAllAttached)
{
    m_onAllAttached = std::move(onAllAttached);
}

void
AttachTracker::Fire()
{
    if (m_ready)
    {
        auto ready = std::move(m_ready);
        m_ready = nullptr;
        ready();
    }
}

void
StartBackgroundDownlink(ns3::Ptr<ns3::Node> server,
                        const ns3::NodeContainer& background,
                        const ns3::Ipv4InterfaceContainer& addresses,
                        const Options& o,
                        std::shared_ptr<BackgroundCounters> counters)
{
    using namespace ns3;
    counters->startSimUs = Simulator::Now().GetMicroSeconds();
    auto jitter = MakeBackgroundJitter();
    for (uint32_t i = 0; i < background.GetN(); ++i)
    {
        Ptr<Socket> sink = Socket::CreateSocket(background.Get(i), UdpSocketFactory::GetTypeId());
        sink->Bind(InetSocketAddress(Ipv4Address::GetAny(), kBackgroundPort));
        sink->SetRecvCallback([counters](Ptr<Socket> socket) {
            while (Ptr<Packet> packet = socket->Recv())
            {
                ++counters->packetsReceived;
                counters->bytesReceived += packet->GetSize();
            }
        });
        Ptr<Socket> socket = Socket::CreateSocket(server, UdpSocketFactory::GetTypeId());
        socket->Connect(InetSocketAddress(addresses.GetAddress(i), kBackgroundPort));
        StartPeriodicSend(server, socket, o.bgBytes, o.bgRate, o.bgJitterMs, jitter);
    }
}

std::string
AttributeDefault(const std::string& type, const std::string& attribute)
{
    ns3::TypeId::AttributeInformation info;
    bool found = ns3::TypeId::LookupByName(type).LookupAttributeByName(attribute, &info);
    NS_ABORT_MSG_IF(!found, "no attribute " << type << "::" << attribute);
    return info.initialValue->SerializeToString(info.checker);
}

void
FinishCellSetup(RadioSetup& setup,
                ns3::Ptr<ns3::Node> server,
                ns3::Ptr<ns3::Node> bs,
                ns3::Ptr<ns3::Node> ego,
                const ns3::NodeContainer& background,
                const ns3::Ipv4InterfaceContainer& ueAddresses,
                std::shared_ptr<AttachTracker> tracker,
                const Options& o)
{
    using namespace ns3;
    setup.senders = {server};
    setup.ego = ego;
    setup.anchors = {bs->GetObject<MobilityModel>()};
    setup.destination = ueAddresses.GetAddress(0);
    setup.broadcast = false;
    setup.background = background;

    Ipv4InterfaceContainer backgroundAddresses;
    for (uint32_t i = 1; i < ueAddresses.GetN(); ++i)
    {
        backgroundAddresses.Add(ueAddresses.Get(i));
    }
    auto counters = std::make_shared<BackgroundCounters>();
    tracker->SetOnAllAttached([server, background, backgroundAddresses, o, counters]() {
        StartBackgroundDownlink(server, background, backgroundAddresses, o, counters);
    });
    setup.whenReady = [tracker](std::function<void()> ready) { tracker->WhenReady(ready); };
    double offeredMbps = o.nBg * o.bgBytes * 8.0 * o.bgRate / 1e6;
    setup.summary = [tracker, counters, offeredMbps]() {
        double seconds =
            counters->startSimUs < 0
                ? 0.0
                : (ns3::Simulator::Now().GetMicroSeconds() - counters->startSimUs) / 1e6;
        return nlohmann::json{
            {"attached_sim_us", tracker->AttachedSimUs()},
            {"background_offered_mbps", offeredMbps},
            {"background_packets_received", counters->packetsReceived},
            {"background_bytes_received", counters->bytesReceived},
            {"background_carried_mbps",
             seconds > 0 ? counters->bytesReceived * 8.0 / seconds / 1e6 : 0.0},
        };
    };
}

}
