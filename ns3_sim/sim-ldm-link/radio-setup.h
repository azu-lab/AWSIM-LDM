#ifndef SIM_LDM_LINK_RADIO_SETUP_H
#define SIM_LDM_LINK_RADIO_SETUP_H

#include "options.h"

#include "ns3/ipv4-address.h"
#include "ns3/mobility-model.h"
#include "ns3/node-container.h"
#include "ns3/object.h"
#include "ns3/vector.h"

#include <functional>
#include <nlohmann/json.hpp>
#include <vector>

namespace simldm
{

struct Scenario
{
    std::vector<ns3::Vector> rsus;
    ns3::Vector bs;
    ns3::Vector egoPosition;
    ns3::Vector egoVelocity;
    std::vector<ns3::Vector> background;
};

Scenario MakeScenario(const Options& options);

struct RadioSetup
{
    std::vector<ns3::Ptr<ns3::Node>> senders;
    ns3::Ptr<ns3::Node> ego;
    std::vector<ns3::Ptr<ns3::MobilityModel>> anchors;
    ns3::Ipv4Address destination;
    bool broadcast{false};
    ns3::NodeContainer background;
    std::vector<ns3::Ptr<ns3::Object>> keepAlive;
    std::function<void(std::function<void()>)> whenReady;
    nlohmann::json details;
    std::function<nlohmann::json()> summary;
};

void SetWifi80211pDefaults();

RadioSetup BuildWifi80211p(const Options& options, const Scenario& scenario);

void SetCellDefaults();

RadioSetup BuildNr(const Options& options, const Scenario& scenario);

RadioSetup BuildLte(const Options& options, const Scenario& scenario);

}

#endif
