#include "cell-common.h"
#include "radio-setup.h"

#include "ns3/antenna-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/nr-module.h"

namespace simldm
{

RadioSetup
BuildNr(const Options& o, const Scenario& s)
{
    using namespace ns3;

    NodeContainer gnb(1);
    NodeContainer ego(1);
    NodeContainer background(o.nBg);
    NodeContainer ues(ego, background);
    InstallCellMobility(gnb.Get(0), ego.Get(0), background, s);

    Config::SetDefault("ns3::NrRlcUm::ReorderingTimer", TimeValue(MilliSeconds(o.nrRlcReorderingMs)));
    Config::SetDefault("ns3::NrRlcUm::OutOfOrderDelivery", BooleanValue(o.nrRlcOutOfOrder));

    auto epc = CreateObject<NrPointToPointEpcHelper>();
    auto beamforming = CreateObject<IdealBeamformingHelper>();
    beamforming->SetAttribute("BeamformingMethod", TypeIdValue(DirectPathBeamforming::GetTypeId()));
    auto nr = CreateObject<NrHelper>();
    nr->SetBeamformingHelper(beamforming);
    nr->SetEpcHelper(epc);
    epc->SetAttribute("S1uLinkDelay", TimeValue(Seconds(0)));

    CcBwpCreator ccBwpCreator;
    CcBwpCreator::SimpleOperationBandConf bandConf(o.nrFrequency, o.nrBandwidth, 1);
    OperationBandInfo band = ccBwpCreator.CreateOperationBandContiguousCc(bandConf);
    auto channel = CreateObject<NrChannelHelper>();
    channel->ConfigureFactories("UMa", "Default", "ThreeGpp");
    channel->SetChannelConditionModelAttribute("UpdatePeriod",
                                               TimeValue(MilliSeconds(o.channelUpdateMs)));
    channel->SetPathlossAttribute("ShadowingEnabled", BooleanValue(true));
    channel->AssignChannelsToBands({band});
    BandwidthPartInfoPtrVector allBwps = CcBwpCreator::GetAllBwps({band});

    nr->SetSchedulerTypeId(TypeId::LookupByName("ns3::NrMacScheduler" + o.nrScheduler));
    nr->SetUeAntennaAttribute("NumRows", UintegerValue(o.ueAntRows));
    nr->SetUeAntennaAttribute("NumColumns", UintegerValue(o.ueAntCols));
    nr->SetUeAntennaAttribute("AntennaElement", PointerValue(CreateObject<IsotropicAntennaModel>()));
    nr->SetGnbAntennaAttribute("NumRows", UintegerValue(o.gnbAntRows));
    nr->SetGnbAntennaAttribute("NumColumns", UintegerValue(o.gnbAntCols));
    nr->SetGnbAntennaAttribute("AntennaElement", PointerValue(CreateObject<IsotropicAntennaModel>()));
    nr->SetGnbPhyAttribute("Numerology", UintegerValue(o.nrNumerology));
    nr->SetGnbPhyAttribute("TxPower", DoubleValue(o.bsTxPowerDbm));
    nr->SetGnbPhyAttribute("Pattern", StringValue(o.nrPattern));
    nr->SetUePhyAttribute("TxPower", DoubleValue(o.ueTxPowerDbm));

    NetDeviceContainer gnbDevs = nr->InstallGnbDevice(gnb, allBwps);
    NetDeviceContainer ueDevs = nr->InstallUeDevice(ues, allBwps);
    auto [server, serverAddress] =
        epc->SetupRemoteHost("100Gb/s", o.mtu, MilliSeconds(o.backhaulDelayMs));
    InternetStackHelper internet;
    internet.Install(ues);
    Ipv4InterfaceContainer ueAddresses = epc->AssignUeIpv4Address(ueDevs);

    auto tracker = std::make_shared<AttachTracker>(ues.GetN());
    for (uint32_t i = 0; i < ueDevs.GetN(); ++i)
    {
        ueDevs.Get(i)->GetObject<NrUeNetDevice>()->GetRrc()->TraceConnectWithoutContext(
            "DrbCreated",
            MakeCallback(&AttachTracker::OnDrbCreated, tracker.get()));
    }
    nr->AttachToClosestGnb(ueDevs, gnbDevs);

    RadioSetup setup;
    FinishCellSetup(setup, server, gnb.Get(0), ego.Get(0), background, ueAddresses, tracker, o);
    setup.keepAlive = {epc, beamforming, nr, channel};

    Ptr<NrGnbPhy> phy = NrHelper::GetGnbPhy(gnbDevs.Get(0), 0);
    EnumValue<NrGnbRrc::NrQosFlowToRlcMapping_t> rlcMapping;
    gnbDevs.Get(0)->GetObject<NrGnbNetDevice>()->GetRrc()->GetAttribute("QosFlowToRlcMapping",
                                                                        rlcMapping);
    BooleanValue rlf;
    NrHelper::GetUePhy(ueDevs.Get(0), 0)->GetAttribute("EnableRlfDetection", rlf);
    setup.details = {
        {"frequency_hz", o.nrFrequency},
        {"bandwidth_hz", o.nrBandwidth},
        {"numerology", phy->GetNumerology()},
        {"pattern", phy->GetPattern()},
        {"scheduler", "ns3::NrMacScheduler" + o.nrScheduler},
        {"channel", "NrChannelHelper::ConfigureFactories(UMa, Default, ThreeGpp)"},
        {"channel_condition_update_ms", o.channelUpdateMs},
        {"channel_model_update_period",
         AttributeDefault("ns3::ThreeGppChannelModel", "UpdatePeriod")},
        {"gnb", {{"tx_power_dbm", phy->GetTxPower()}, {"antenna", {o.gnbAntRows, o.gnbAntCols}}}},
        {"ue",
         {{"tx_power_dbm", NrHelper::GetUePhy(ueDevs.Get(0), 0)->GetTxPower()},
          {"antenna", {o.ueAntRows, o.ueAntCols}},
          {"rlf_detection", rlf.Get()}}},
        {"beamforming", "ns3::DirectPathBeamforming"},
        {"rlc",
         {{"mode", rlcMapping.Get() == NrGnbRrc::RLC_UM_ALWAYS ? "UM" : "not UM"},
          {"reordering_timer", AttributeDefault("ns3::NrRlcUm", "ReorderingTimer")},
          {"out_of_order_delivery", AttributeDefault("ns3::NrRlcUm", "OutOfOrderDelivery")},
          {"max_tx_buffer_bytes", AttributeDefault("ns3::NrRlcUm", "MaxTxBufferSize")}}},
        {"server_address", [&] {
             std::ostringstream text;
             text << serverAddress;
             return text.str();
         }()},
        {"backhaul_delay_ms", o.backhaulDelayMs},
    };
    return setup;
}

}
