#include "options.h"

#include "ns3/abort.h"

#include <fstream>

namespace simldm
{

OptionTable::OptionTable(ns3::CommandLine& cmd, Options& o)
    : m_cmd(cmd)
{
    Add("mode",
        "bridge: real time, driven by the relay over UDP (design 4.3); standalone: send "
        "msgBytes from every RSU every 1/msgRate s by itself; replay: play the TX and POS lines "
        "of replayFile at their times",
        o.mode);
    Add("tech", "Radio technology: wifi (802.11p), nr (5G NR via a gNB), lte (LTE via an eNB)", o.tech);
    Add("realtime", "standalone and replay: run in real time (bridge always does)", o.realtime);
    Add("runId", "Run name for the records (bridge: overwritten by HELLO)", o.runId);
    Add("outDir", "Directory for ns3_tx.csv, ns3_rx.csv, ns3_lag.csv, ns3_config.json, ...", o.outDir);
    Add("config", "Flat JSON object of these options; the command line overrides it", o.config);
    Add("replayFile",
        "replay: lines \"<sim_s> <TX or POS line of design 4.3>\" in time order (# starts a comment)",
        o.replayFile);
    Add("controlPort", "bridge: UDP port on 127.0.0.1 for the relay", o.controlPort);
    Add("maxDuration", "bridge: stop after this many seconds if STOP never arrives", o.maxDuration);
    Add("duration", "standalone and replay: simulated seconds", o.duration);

    Add("segmentBytes", "Bytes per UDP datagram when splitting a message (design 4.5)", o.segmentBytes);
    Add("msgBytes", "standalone: bytes of one LDM message", o.msgBytes);
    Add("msgObjects", "standalone: objects in one LDM message (recorded only)", o.msgObjects);
    Add("msgRate", "standalone: LDM messages per second", o.msgRate);
    Add("txStart", "standalone: time of the first LDM message [s]", o.txStart);

    Add("lagProbeMs", "Period of the lag probe RealtimeNow() - Now() [ms]", o.lagProbeMs);
    Add("statPeriodMs", "Period of STAT (max and 99th percentile of the lag) [ms]", o.statPeriodMs);
    Add("lagWarmup", "Seconds at the start left out of the lag summary (design 6.1)", o.lagWarmup);

    Add("originX", "Map x of the ns-3 origin (scenario intersection centre) [m]", o.originX);
    Add("originY", "Map y of the ns-3 origin [m]", o.originY);
    Add("rsuX", "Map x of the RSU [m]", o.rsuX);
    Add("rsuY", "Map y of the RSU [m]", o.rsuY);
    Add("rsuSites",
        "wifi: RSUs as x:y,x:y,... in map coordinates [m]; TX names them by their index from 0. "
        "Empty: one RSU at rsuX, rsuY",
        o.rsuSites);
    Add("rsuHeight", "Antenna height of every RSU [m]", o.rsuHeight);
    Add("rsuTxJitterMs",
        "Each message waits a uniform time up to this before its sender sends it [ms] (several RSUs "
        "would otherwise start together). Counts in air_us",
        o.rsuTxJitterMs);
    Add("egoX", "ns-3 x of the ego until the first POS [m]", o.egoX);
    Add("egoY", "ns-3 y of the ego until the first POS [m]", o.egoY);
    Add("egoHeight", "Ego antenna height until the first POS [m]", o.egoHeight);
    Add("egoVx", "ns-3 x velocity of the ego until the first POS [m/s]", o.egoVx);
    Add("egoVy", "ns-3 y velocity of the ego until the first POS [m/s]", o.egoVy);

    Add("nBg",
        "Background stations (design 5.6). wifi: vehicles that broadcast; nr / lte: UEs that "
        "receive bgBytes at bgRate from the RSU server",
        o.nBg);
    Add("bgBytes", "Bytes per background packet", o.bgBytes);
    Add("bgRate", "Background packets per second per station", o.bgRate);
    Add("bgJitterMs", "Uniform jitter of each background interval [ms]", o.bgJitterMs);
    Add("bgLayout",
        "disk: uniform within bgRadius of bgAround; cross: on the two roads through bgAround; "
        "line: on the road along x through bgAround; route: one station in each of nBg equal "
        "stretches of the polyline in bgRouteFile, within bgRouteHalfWidth of it",
        o.bgLayout);
    Add("bgAround", "disk / cross / line: centre of the layout, origin or bs", o.bgAround);
    Add("bgRadius", "disk / cross / line: distance from bgAround [m]", o.bgRadius);
    Add("bgRoadHalfWidth", "cross / line: half width of a road [m]", o.bgRoadHalfWidth);
    Add("bgRouteFile", "route: CSV of x,y in map coordinates along the route [m]", o.bgRouteFile);
    Add("bgRouteHalfWidth", "route: largest distance from the route line [m]", o.bgRouteHalfWidth);
    Add("bgHeight", "Background antenna height [m]", o.bgHeight);

    Add("wifiChannel", "802.11p channel number (10 MHz; 180 = ITS-G5 CCH, 5.900 GHz)", o.wifiChannel);
    Add("wifiTxPowerDbm", "802.11p transmit power of every station [dBm]", o.wifiTxPowerDbm);
    Add("wifiMode", "802.11p data and broadcast mode", o.wifiMode);
    Add("mtu", "IP MTU of the radio devices [bytes]", o.mtu);
    Add("channelUpdateMs", "Update period of the 3GPP LOS / NLOSv condition [ms]", o.channelUpdateMs);
    Add("fading", "802.11p: Nakagami fading after the 3GPP V2V urban model", o.fading);

    Add("bsX", "nr / lte: map x of the base station [m]", o.bsX);
    Add("bsY", "nr / lte: map y of the base station [m]", o.bsY);
    Add("bsHeight", "nr / lte: base station antenna height [m]", o.bsHeight);
    Add("bsTxPowerDbm", "nr / lte: base station transmit power [dBm]", o.bsTxPowerDbm);
    Add("ueTxPowerDbm",
        "nr / lte: UE transmit power [dBm] (3GPP power class 3; the ns-3 defaults of 2 dBm "
        "for NR and 10 dBm for LTE lose the uplink feedback at the cell edge, design 12.3)",
        o.ueTxPowerDbm);
    Add("backhaulDelayMs", "nr / lte: delay of the RSU server to core link [ms]", o.backhaulDelayMs);

    Add("nrFrequency", "nr: carrier frequency [Hz] (n78)", o.nrFrequency);
    Add("nrBandwidth", "nr: channel bandwidth [Hz]", o.nrBandwidth);
    Add("nrNumerology", "nr: numerology (1: 30 kHz, 0.5 ms slots)", o.nrNumerology);
    Add("nrPattern",
        "nr: TDD slot pattern of the gNB (DL, UL, S, F per slot; DDDSU as GSMA recommends)",
        o.nrPattern);
    Add("nrScheduler", "nr: TdmaRR, TdmaPF, OfdmaRR or OfdmaPF (ns3::NrMacScheduler<name>)", o.nrScheduler);
    Add("nrRlcReorderingMs",
        "nr: RLC UM t-Reordering [ms]; long enough for 3 HARQ retransmissions with DDDSU",
        o.nrRlcReorderingMs);
    Add("nrRlcOutOfOrder",
        "nr: RLC UM OutOfOrderDelivery (loses segmented SDUs in 5G-LENA v5.1)",
        o.nrRlcOutOfOrder);
    Add("gnbAntRows", "nr: gNB antenna rows", o.gnbAntRows);
    Add("gnbAntCols", "nr: gNB antenna columns", o.gnbAntCols);
    Add("ueAntRows", "nr: UE antenna rows", o.ueAntRows);
    Add("ueAntCols", "nr: UE antenna columns", o.ueAntCols);

    Add("lteEarfcn", "lte: downlink EARFCN (100: band 1, 2.14 GHz); uplink is +18000", o.lteEarfcn);
    Add("lteRb", "lte: resource blocks in each direction (100: 20 MHz)", o.lteRb);
    Add("lteScheduler", "lte: MAC scheduler type", o.lteScheduler);
    Add("lteRlcReorderingMs", "lte: RLC UM t-Reordering [ms]", o.lteRlcReorderingMs);
}

nlohmann::json
OptionTable::ToJson() const
{
    nlohmann::json out = nlohmann::json::object();
    for (const auto& write : m_writers)
    {
        write(out);
    }
    return out;
}

std::vector<std::string>
ExpandConfigFile(int argc, char* argv[])
{
    const std::string prefix = "--config=";
    std::vector<std::string> fromFile;
    for (int i = 1; i < argc; ++i)
    {
        std::string arg = argv[i];
        if (arg.rfind(prefix, 0) != 0)
        {
            continue;
        }
        std::string path = arg.substr(prefix.size());
        std::ifstream in(path);
        NS_ABORT_MSG_IF(!in, "cannot open --config file " << path);
        nlohmann::json doc = nlohmann::json::parse(in);
        NS_ABORT_MSG_IF(!doc.is_object(), "--config file must hold one JSON object: " << path);
        for (const auto& [key, value] : doc.items())
        {
            std::string text;
            if (value.is_string())
            {
                text = value.get<std::string>();
            }
            else if (value.is_boolean() || value.is_number())
            {
                text = value.dump();
            }
            else
            {
                NS_ABORT_MSG("--config: value of " << key << " must be a string, number or bool");
            }
            fromFile.push_back("--" + key + "=" + text);
        }
    }
    std::vector<std::string> args{argv[0]};
    args.insert(args.end(), fromFile.begin(), fromFile.end());
    args.insert(args.end(), argv + 1, argv + argc);
    return args;
}

}
