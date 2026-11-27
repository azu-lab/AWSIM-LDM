#ifndef SIM_LDM_LINK_LAG_MONITOR_H
#define SIM_LDM_LINK_LAG_MONITOR_H

#include "csv-log.h"

#include "ns3/nstime.h"
#include "ns3/realtime-simulator-impl.h"

#include <functional>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace simldm
{

class LagMonitor
{
  public:
    using StatCallback = std::function<void(int64_t, int64_t, int64_t, uint32_t)>;

    LagMonitor(ns3::Time probePeriod,
               ns3::Time statPeriod,
               const std::string& outDir,
               StatCallback onStat);

    void Start();

    nlohmann::json Summary(ns3::Time warmup) const;
    void Close();

  private:
    void Probe();
    void Report();

    ns3::Ptr<ns3::RealtimeSimulatorImpl> m_realtime;
    ns3::Time m_probePeriod;
    ns3::Time m_statPeriod;
    StatCallback m_onStat;
    std::vector<int64_t> m_window;
    std::vector<int64_t> m_simUs;
    std::vector<int64_t> m_lagUs;
    CsvLog m_log;
};

}

#endif
