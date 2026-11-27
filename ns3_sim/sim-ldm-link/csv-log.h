#ifndef SIM_LDM_LINK_CSV_LOG_H
#define SIM_LDM_LINK_CSV_LOG_H

#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace simldm
{

class CsvLog
{
  public:
    CsvLog(const std::string& path, const std::string& header);

    template <typename... Fields>
    void Row(const Fields&... fields)
    {
        bool first = true;
        ((m_out << (first ? "" : ",") << fields, first = false), ...);
        m_out << '\n';
    }

    void Close();

  private:
    std::vector<char> m_buffer;
    std::ofstream m_out;
};

}

#endif
