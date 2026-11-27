#include "background-traffic.h"
#include "radio-setup.h"

#include "ns3/buildings-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/propagation-module.h"
#include "ns3/wifi-module.h"

#include <string>

namespace simldm
{

namespace
{

double
DoubleAttribute(ns3::Ptr<ns3::Object> object, const std::string& name)
{
    ns3::DoubleValue value;
    object->GetAttribute(name, value);
    return value.Get();
}

}

void
SetWifi80211pDefaults()
{
    ns3::Config::SetDefault("ns3::NakagamiPropagationLossModel::m0", ns3::DoubleValue(1.0));
    ns3::Config::SetDefault("ns3::NakagamiPropagationLossModel::m1", ns3::DoubleValue(1.0));
    ns3::Config::SetDefault("ns3::NakagamiPropagationLossModel::m2", ns3::DoubleValue(1.0));
}

RadioSetup
BuildWifi80211p(const Options& o, const Scenario& s)
{
    using namespace ns3;

    NodeContainer rsu(s.rsus.size());
    NodeContainer ego(1);
    NodeContainer background(o.nBg);
    NodeContainer all(rsu, ego, background);

    MobilityHelper fixed;
    fixed.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    fixed.Install(rsu);
    fixed.Install(background);
    MobilityHelper moving;
    moving.SetMobilityModel("ns3::ConstantVelocityMobilityModel");
    moving.Install(ego);
    for (uint32_t i = 0; i < rsu.GetN(); ++i)
    {
        rsu.Get(i)->GetObject<MobilityModel>()->SetPosition(s.rsus[i]);
    }
    auto egoMobility = ego.Get(0)->GetObject<ConstantVelocityMobilityModel>();
    egoMobility->SetPosition(s.egoPosition);
    egoMobility->SetVelocity(s.egoVelocity);
    for (uint32_t i = 0; i < background.GetN(); ++i)
    {
        background.Get(i)->GetObject<MobilityModel>()->SetPosition(s.background[i]);
    }
    BuildingsHelper::Install(all);

    double frequencyHz = (5000.0 + 5.0 * o.wifiChannel) * 1e6;
    auto condition = CreateObject<ThreeGppV2vUrbanChannelConditionModel>();
    condition->SetAttribute("UpdatePeriod", TimeValue(MilliSeconds(o.channelUpdateMs)));
    auto pathloss = CreateObject<ThreeGppV2vUrbanPropagationLossModel>();
    pathloss->SetAttribute("Frequency", DoubleValue(frequencyHz));
    pathloss->SetAttribute("ChannelConditionModel", PointerValue(condition));
    Ptr<NakagamiPropagationLossModel> nakagami;
    if (o.fading)
    {
        nakagami = CreateObject<NakagamiPropagationLossModel>();
        pathloss->SetNext(nakagami);
    }
    auto channel = CreateObject<YansWifiChannel>();
    channel->SetPropagationLossModel(pathloss);
    channel->SetPropagationDelayModel(CreateObject<ConstantSpeedPropagationDelayModel>());

    std::string channelSettings = "{" + std::to_string(o.wifiChannel) + ", 10, BAND_5GHZ, 0}";
    YansWifiPhyHelper phy;
    phy.SetChannel(channel);
    phy.Set("ChannelSettings", StringValue(channelSettings));
    phy.Set("TxPowerStart", DoubleValue(o.wifiTxPowerDbm));
    phy.Set("TxPowerEnd", DoubleValue(o.wifiTxPowerDbm));
    WifiHelper wifi;
    wifi.SetStandard(WIFI_STANDARD_80211p);
    wifi.SetRemoteStationManager("ns3::ConstantRateWifiManager",
                                 "DataMode",
                                 StringValue(o.wifiMode),
                                 "ControlMode",
                                 StringValue("OfdmRate6MbpsBW10MHz"),
                                 "NonUnicastMode",
                                 StringValue(o.wifiMode));
    WifiMacHelper mac;
    mac.SetType("ns3::AdhocWifiMac", "QosSupported", BooleanValue(true));
    NetDeviceContainer devices = wifi.Install(phy, mac, all);
    for (uint32_t i = 0; i < devices.GetN(); ++i)
    {
        devices.Get(i)->SetMtu(o.mtu);
    }
    InternetStackHelper internet;
    internet.Install(all);
    Ipv4AddressHelper addresses;
    addresses.SetBase("10.1.0.0", "255.255.0.0");
    addresses.Assign(devices);

    auto jitter = MakeBackgroundJitter();
    for (uint32_t i = 0; i < background.GetN(); ++i)
    {
        Ptr<Socket> socket = Socket::CreateSocket(background.Get(i), UdpSocketFactory::GetTypeId());
        socket->SetAllowBroadcast(true);
        socket->Connect(InetSocketAddress(Ipv4Address::GetBroadcast(), kBackgroundPort));
        StartPeriodicSend(background.Get(i), socket, o.bgBytes, o.bgRate, o.bgJitterMs, jitter);
    }

    RadioSetup setup;
    for (uint32_t i = 0; i < rsu.GetN(); ++i)
    {
        setup.senders.push_back(rsu.Get(i));
        setup.anchors.push_back(rsu.Get(i)->GetObject<MobilityModel>());
    }
    setup.ego = ego.Get(0);
    setup.broadcast = true;
    setup.background = background;
    setup.details = {
        {"standard", "WIFI_STANDARD_80211p"},
        {"channel_settings", channelSettings},
        {"frequency_hz", frequencyHz},
        {"pathloss", "ns3::ThreeGppV2vUrbanPropagationLossModel"},
        {"channel_condition", "ns3::ThreeGppV2vUrbanChannelConditionModel"},
        {"channel_update_ms", o.channelUpdateMs},
    };
    BooleanValue shadowing;
    pathloss->GetAttribute("ShadowingEnabled", shadowing);
    setup.details["shadowing"] = shadowing.Get();
    if (nakagami)
    {
        setup.details["nakagami"] = {
            {"Distance1", DoubleAttribute(nakagami, "Distance1")},
            {"Distance2", DoubleAttribute(nakagami, "Distance2")},
            {"m0", DoubleAttribute(nakagami, "m0")},
            {"m1", DoubleAttribute(nakagami, "m1")},
            {"m2", DoubleAttribute(nakagami, "m2")},
        };
    }
    return setup;
}

}
