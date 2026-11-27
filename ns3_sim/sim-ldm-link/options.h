#ifndef SIM_LDM_LINK_OPTIONS_H
#define SIM_LDM_LINK_OPTIONS_H

#include "ns3/command-line.h"

#include <cstdint>
#include <functional>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace simldm
{

struct Options
{
    std::string mode = "bridge";
    std::string tech = "wifi";
    bool realtime = false;
    std::string runId;
    std::string outDir = ".";
    std::string config;
    std::string replayFile;
    uint16_t controlPort = 50000;
    double maxDuration = 3600.0;
    double duration = 32.0;

    uint32_t segmentBytes = 1400;
    uint32_t msgBytes = 2956;
    uint32_t msgObjects = 80;
    double msgRate = 10.0;
    double txStart = 2.0;

    double lagProbeMs = 1.0;
    double statPeriodMs = 1000.0;
    double lagWarmup = 5.0;

    double originX = 0.0;
    double originY = 0.0;
    double rsuX = 0.0;
    double rsuY = 0.0;
    std::string rsuSites;
    double rsuHeight = 5.0;
    double rsuTxJitterMs = 0.0;
    double egoX = 0.0;
    double egoY = 0.0;
    double egoHeight = 1.5;
    double egoVx = 0.0;
    double egoVy = 0.0;

    uint32_t nBg = 0;
    uint32_t bgBytes = 300;
    double bgRate = 10.0;
    double bgJitterMs = 5.0;
    std::string bgLayout = "disk";
    std::string bgAround = "origin";
    double bgRadius = 300.0;
    double bgRoadHalfWidth = 6.0;
    std::string bgRouteFile;
    double bgRouteHalfWidth = 10.0;
    double bgHeight = 1.5;

    uint32_t wifiChannel = 180;
    double wifiTxPowerDbm = 23.0;
    std::string wifiMode = "OfdmRate6MbpsBW10MHz";
    uint32_t mtu = 1500;
    double channelUpdateMs = 100.0;
    bool fading = true;

    double bsX = 0.0;
    double bsY = 0.0;
    double bsHeight = 25.0;
    double bsTxPowerDbm = 40.0;
    double ueTxPowerDbm = 23.0;
    double backhaulDelayMs = 0.0;

    double nrFrequency = 3.5e9;
    double nrBandwidth = 20e6;
    uint32_t nrNumerology = 1;
    std::string nrPattern = "DL|DL|DL|S|UL|";
    std::string nrScheduler = "TdmaRR";
    double nrRlcReorderingMs = 20.0;
    bool nrRlcOutOfOrder = false;
    uint32_t gnbAntRows = 4;
    uint32_t gnbAntCols = 4;
    uint32_t ueAntRows = 1;
    uint32_t ueAntCols = 1;

    uint32_t lteEarfcn = 100;
    uint32_t lteRb = 100;
    std::string lteScheduler = "ns3::PfFfMacScheduler";
    double lteRlcReorderingMs = 100.0;

    bool IsCell() const
    {
        return tech == "nr" || tech == "lte";
    }

    bool IsBridge() const
    {
        return mode == "bridge";
    }

    bool IsReplay() const
    {
        return mode == "replay";
    }
};

class OptionTable
{
  public:
    OptionTable(ns3::CommandLine& cmd, Options& options);

    nlohmann::json ToJson() const;

  private:
    template <typename T>
    void Add(const std::string& name, const std::string& help, T& value)
    {
        m_cmd.AddValue(name, help, value);
        m_writers.emplace_back([name, &value](nlohmann::json& out) { out[name] = value; });
    }

    ns3::CommandLine& m_cmd;
    std::vector<std::function<void(nlohmann::json&)>> m_writers;
};

std::vector<std::string> ExpandConfigFile(int argc, char* argv[]);

}

#endif
