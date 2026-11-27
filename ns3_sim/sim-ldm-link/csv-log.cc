#include "csv-log.h"

#include "ns3/abort.h"

namespace simldm
{

CsvLog::CsvLog(const std::string& path, const std::string& header)
    : m_buffer(1 << 20)
{
    m_out.rdbuf()->pubsetbuf(m_buffer.data(), m_buffer.size());
    m_out.open(path);
    NS_ABORT_MSG_IF(!m_out, "cannot write " << path);
    m_out.setf(std::ios::fixed);
    m_out.precision(3);
    m_out << header << '\n';
}

void
CsvLog::Close()
{
    if (m_out.is_open())
    {
        m_out.close();
    }
}

}
