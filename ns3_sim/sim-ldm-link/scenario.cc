#include "radio-setup.h"

#include "ns3/abort.h"
#include "ns3/random-variable-stream.h"

#include <cmath>
#include <fstream>
#include <sstream>

namespace simldm
{

namespace
{

constexpr int64_t kPlacementStream = 1000;

std::vector<ns3::Vector>
ParseSites(const std::string& text, const Options& o)
{
    std::vector<ns3::Vector> sites;
    std::istringstream list(text);
    std::string item;
    while (std::getline(list, item, ','))
    {
        double x = 0;
        double y = 0;
        char colon = 0;
        std::istringstream in(item);
        NS_ABORT_MSG_IF(!(in >> x >> colon >> y) || colon != ':' || (in >> std::ws, !in.eof()),
                        "rsuSites: cannot read \"" << item << "\" as x:y");
        sites.emplace_back(x - o.originX, y - o.originY, o.rsuHeight);
    }
    NS_ABORT_MSG_IF(sites.empty(), "rsuSites holds no site");
    return sites;
}

std::vector<ns3::Vector>
ReadRoute(const Options& o)
{
    std::ifstream in(o.bgRouteFile);
    NS_ABORT_MSG_IF(!in, "cannot open bgRouteFile " << o.bgRouteFile);
    std::vector<ns3::Vector> route;
    std::string line;
    while (std::getline(in, line))
    {
        double x = 0;
        double y = 0;
        char comma = 0;
        std::istringstream fields(line);
        if (fields >> x >> comma >> y && comma == ',')
        {
            route.emplace_back(x - o.originX, y - o.originY, 0.0);
        }
    }
    NS_ABORT_MSG_IF(route.size() < 2, "bgRouteFile needs two points or more: " << o.bgRouteFile);
    return route;
}

std::vector<ns3::Vector>
PlaceAlongRoute(const std::vector<ns3::Vector>& route,
                const Options& o,
                ns3::Ptr<ns3::UniformRandomVariable> u)
{
    std::vector<double> at{0.0};
    for (size_t i = 1; i < route.size(); ++i)
    {
        at.push_back(at.back() + std::hypot(route[i].x - route[i - 1].x, route[i].y - route[i - 1].y));
    }
    double length = at.back();
    std::vector<ns3::Vector> placed;
    size_t segment = 1;
    for (uint32_t i = 0; i < o.nBg; ++i)
    {
        double s = (i + u->GetValue()) * length / o.nBg;
        double across = u->GetValue(-o.bgRouteHalfWidth, o.bgRouteHalfWidth);
        while (segment + 1 < route.size() && at[segment] < s)
        {
            ++segment;
        }
        const ns3::Vector& a = route[segment - 1];
        const ns3::Vector& b = route[segment];
        double span = at[segment] - at[segment - 1];
        double f = span > 0 ? (s - at[segment - 1]) / span : 0.0;
        double dx = span > 0 ? (b.x - a.x) / span : 1.0;
        double dy = span > 0 ? (b.y - a.y) / span : 0.0;
        placed.emplace_back(a.x + f * (b.x - a.x) - dy * across,
                            a.y + f * (b.y - a.y) + dx * across,
                            o.bgHeight);
    }
    return placed;
}

}

Scenario
MakeScenario(const Options& o)
{
    Scenario s;
    if (o.rsuSites.empty())
    {
        s.rsus.emplace_back(o.rsuX - o.originX, o.rsuY - o.originY, o.rsuHeight);
    }
    else
    {
        s.rsus = ParseSites(o.rsuSites, o);
    }
    s.bs = ns3::Vector(o.bsX - o.originX, o.bsY - o.originY, o.bsHeight);
    s.egoPosition = ns3::Vector(o.egoX, o.egoY, o.egoHeight);
    s.egoVelocity = ns3::Vector(o.egoVx, o.egoVy, 0.0);

    auto u = ns3::CreateObject<ns3::UniformRandomVariable>();
    u->SetStream(kPlacementStream);
    if (o.bgLayout == "route")
    {
        if (o.nBg > 0)
        {
            s.background = PlaceAlongRoute(ReadRoute(o), o, u);
        }
        return s;
    }
    NS_ABORT_MSG_IF(o.bgAround != "origin" && o.bgAround != "bs", "unknown bgAround " << o.bgAround);
    ns3::Vector centre = o.bgAround == "bs" ? s.bs : ns3::Vector(0, 0, 0);
    for (uint32_t i = 0; i < o.nBg; ++i)
    {
        double x = 0;
        double y = 0;
        if (o.bgLayout == "disk")
        {
            double r = o.bgRadius * std::sqrt(u->GetValue());
            double angle = u->GetValue(0.0, 2 * M_PI);
            x = r * std::cos(angle);
            y = r * std::sin(angle);
        }
        else if (o.bgLayout == "cross" || o.bgLayout == "line")
        {
            bool alongX = o.bgLayout == "line" || u->GetValue() < 0.5;
            double along = u->GetValue(-o.bgRadius, o.bgRadius);
            double across = u->GetValue(-o.bgRoadHalfWidth, o.bgRoadHalfWidth);
            x = alongX ? along : across;
            y = alongX ? across : along;
        }
        else
        {
            NS_ABORT_MSG("unknown bgLayout " << o.bgLayout);
        }
        s.background.emplace_back(centre.x + x, centre.y + y, o.bgHeight);
    }
    return s;
}

}
