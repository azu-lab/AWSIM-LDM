#include "cell-common.h"
#include "radio-setup.h"

#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/lte-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/propagation-module.h"

#include <sstream>

namespace simldm
{

namespace
{

const ns3::Ipv4Address kUeNetwork("7.0.0.0");
const ns3::Ipv4Mask kUeMask("255.0.0.0");

}

RadioSetup
BuildLte(const Options& o, const Scenario& s)
{
    using namespace ns3;

    NodeContainer enb(1);
    NodeContainer ego(1);
    NodeContainer background(o.nBg);
    NodeContainer ues(ego, background);
    InstallCellMobility(enb.Get(0), ego.Get(0), background, s);

    Config::SetDefault("ns3::LteRlcUm::ReorderingTimer", TimeValue(MilliSeconds(o.lteRlcReorderingMs)));
    Config::SetDefault("ns3::LteEnbPhy::TxPower", DoubleValue(o.bsTxPowerDbm));
    Config::SetDefault("ns3::LteUePhy::TxPower", DoubleValue(o.ueTxPowerDbm));

    auto epc = CreateObject<PointToPointEpcHelper>();
    auto lte = CreateObject<LteHelper>();
    lte->SetEpcHelper(epc);
    auto condition = CreateObject<ThreeGppUmaChannelConditionModel>();
    condition->SetAttribute("UpdatePeriod", TimeValue(MilliSeconds(o.channelUpdateMs)));
    lte->SetAttribute("PathlossModel", StringValue("ns3::ThreeGppUmaPropagationLossModel"));
    lte->SetPathlossModelAttribute("ChannelConditionModel", PointerValue(condition));
    lte->SetPathlossModelAttribute("ShadowingEnabled", BooleanValue(true));
    lte->SetEnbDeviceAttribute("DlBandwidth", UintegerValue(o.lteRb));
    lte->SetEnbDeviceAttribute("UlBandwidth", UintegerValue(o.lteRb));
    lte->SetEnbDeviceAttribute("DlEarfcn", UintegerValue(o.lteEarfcn));
    lte->SetEnbDeviceAttribute("UlEarfcn", UintegerValue(o.lteEarfcn + 18000));
    lte->SetSchedulerType(o.lteScheduler);
    NetDeviceContainer enbDevs = lte->InstallEnbDevice(enb);
    NetDeviceContainer ueDevs = lte->InstallUeDevice(ues);

    NodeContainer servers(1);
    Ptr<Node> server = servers.Get(0);
    InternetStackHelper internet;
    internet.Install(servers);
    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", DataRateValue(DataRate("100Gb/s")));
    p2p.SetDeviceAttribute("Mtu", UintegerValue(o.mtu));
    p2p.SetChannelAttribute("Delay", TimeValue(MilliSeconds(o.backhaulDelayMs)));
    NetDeviceContainer serverLink = p2p.Install(epc->GetPgwNode(), server);
    Ipv4AddressHelper serverAddresses;
    serverAddresses.SetBase("1.0.0.0", "255.0.0.0");
    Ipv4InterfaceContainer serverInterfaces = serverAddresses.Assign(serverLink);
    Ipv4StaticRoutingHelper routing;
    routing.GetStaticRouting(server->GetObject<Ipv4>())->AddNetworkRouteTo(kUeNetwork, kUeMask, 1);

    internet.Install(ues);
    Ipv4InterfaceContainer ueAddresses = epc->AssignUeIpv4Address(ueDevs);

    auto tracker = std::make_shared<AttachTracker>(ues.GetN());
    for (uint32_t i = 0; i < ueDevs.GetN(); ++i)
    {
        ueDevs.Get(i)->GetObject<LteUeNetDevice>()->GetRrc()->TraceConnectWithoutContext(
            "DrbCreated",
            MakeCallback(&AttachTracker::OnDrbCreated, tracker.get()));
    }
    lte->Attach(ueDevs, enbDevs.Get(0));

    RadioSetup setup;
    FinishCellSetup(setup, server, enb.Get(0), ego.Get(0), background, ueAddresses, tracker, o);
    setup.keepAlive = {epc, lte, condition};

    auto enbDev = enbDevs.Get(0)->GetObject<LteEnbNetDevice>();
    EnumValue<LteEnbRrc::LteEpsBearerToRlcMapping_t> rlcMapping;
    enbDev->GetRrc()->GetAttribute("EpsBearerToRlcMapping", rlcMapping);
    std::ostringstream serverAddress;
    serverAddress << serverInterfaces.GetAddress(1);
    setup.details = {
        {"dl_earfcn", enbDev->GetDlEarfcn()},
        {"ul_earfcn", enbDev->GetUlEarfcn()},
        {"dl_frequency_hz", LteSpectrumValueHelper::GetCarrierFrequency(enbDev->GetDlEarfcn())},
        {"resource_blocks", {enbDev->GetDlBandwidth(), enbDev->GetUlBandwidth()}},
        {"scheduler", o.lteScheduler},
        {"pathloss", "ns3::ThreeGppUmaPropagationLossModel"},
        {"channel_condition", "ns3::ThreeGppUmaChannelConditionModel"},
        {"channel_condition_update_ms", o.channelUpdateMs},
        {"fast_fading", false},
        {"enb_tx_power_dbm", enbDev->GetPhy()->GetTxPower()},
        {"ue_tx_power_dbm", AttributeDefault("ns3::LteUePhy", "TxPower")},
        {"ue_rlf_detection", AttributeDefault("ns3::LteUePhy", "EnableRlfDetection")},
        {"rlc",
         {{"mode", rlcMapping.Get() == LteEnbRrc::RLC_UM_ALWAYS ? "UM" : "not UM"},
          {"reordering_timer", AttributeDefault("ns3::LteRlcUm", "ReorderingTimer")},
          {"max_tx_buffer_bytes", AttributeDefault("ns3::LteRlcUm", "MaxTxBufferSize")}}},
        {"server_address", serverAddress.str()},
        {"backhaul_delay_ms", o.backhaulDelayMs},
    };
    return setup;
}

}
