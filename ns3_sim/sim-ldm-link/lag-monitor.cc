#include "lag-monitor.h"

#include "control-channel.h"
#include "ldm-link.h"

#include "ns3/abort.h"
#include "ns3/simulator.h"

#include <algorithm>

namespace simldm
{

LagMonitor::LagMonitor(ns3::Time probePeriod,
                       ns3::Time statPeriod,
                       const std::string& outDir,
                       StatCallback onStat)
    : m_probePeriod(probePeriod),
      m_statPeriod(statPeriod),
      m_onStat(std::move(onStat)),
      m_log(outDir + "/ns3_lag.csv", "sim_us,wall_us,lag_us")
{
}

void
LagMonitor::Start()
{
    m_realtime = ns3::DynamicCast<ns3::RealtimeSimulatorImpl>(ns3::Simulator::GetImplementation());
    NS_ABORT_MSG_IF(!m_realtime, "the lag monitor needs ns3::RealtimeSimulatorImpl");
    ns3::Simulator::Schedule(m_probePeriod, &LagMonitor::Probe, this);
    ns3::Simulator::Schedule(m_statPeriod, &LagMonitor::Report, this);
}

void
LagMonitor::Probe()
{
    int64_t simUs = ns3::Simulator::Now().GetMicroSeconds();
    int64_t lagUs = (m_realtime->RealtimeNow() - ns3::Simulator::Now()).GetMicroSeconds();
    m_window.push_back(lagUs);
    m_simUs.push_back(simUs);
    m_lagUs.push_back(lagUs);
    m_log.Row(simUs, WallMicros(), lagUs);
    ns3::Simulator::Schedule(m_probePeriod, &LagMonitor::Probe, this);
}

void
LagMonitor::Report()
{
    if (!m_window.empty())
    {
        std::vector<double> window(m_window.begin(), m_window.end());
        m_onStat(ns3::Simulator::Now().GetMicroSeconds(),
                 *std::max_element(m_window.begin(), m_window.end()),
                 static_cast<int64_t>(Percentile(window, 0.99)),
                 m_window.size());
        m_window.clear();
    }
    ns3::Simulator::Schedule(m_statPeriod, &LagMonitor::Report, this);
}

nlohmann::json
LagMonitor::Summary(ns3::Time warmup) const
{
    std::vector<double> lag;
    size_t over1ms = 0;
    for (size_t i = 0; i < m_lagUs.size(); ++i)
    {
        if (m_simUs[i] < warmup.GetMicroSeconds())
        {
            continue;
        }
        lag.push_back(m_lagUs[i]);
        over1ms += m_lagUs[i] > 1000 ? 1 : 0;
    }
    if (lag.empty())
    {
        return {{"n_probe", 0}};
    }
    return {
        {"n_probe", lag.size()},
        {"warmup_s", warmup.GetSeconds()},
        {"p50_us", Percentile(lag, 0.50)},
        {"p99_us", Percentile(lag, 0.99)},
        {"max_us", Percentile(lag, 1.0)},
        {"over_1ms_ratio", double(over1ms) / lag.size()},
    };
}

void
LagMonitor::Close()
{
    m_log.Close();
}

}
