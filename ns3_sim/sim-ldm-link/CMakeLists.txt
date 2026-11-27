file(GLOB sim_ldm_link_sources CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.cc)

file(STRINGS ${PROJECT_SOURCE_DIR}/VERSION sim_ldm_ns3_version LIMIT_COUNT 1)
set(sim_ldm_nr_version "none")
if(EXISTS ${PROJECT_SOURCE_DIR}/contrib/nr/.git)
  execute_process(
    COMMAND git -C ${PROJECT_SOURCE_DIR}/contrib/nr describe --tags --always --dirty
    OUTPUT_VARIABLE sim_ldm_nr_version
    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET
  )
endif()

build_exec(
  EXECNAME sim-ldm-link
  SOURCE_FILES ${sim_ldm_link_sources}
  LIBRARIES_TO_LINK "${ns3-libs}" "${ns3-contrib-libs}"
  EXECUTABLE_DIRECTORY_PATH ${CMAKE_OUTPUT_DIRECTORY}/scratch/sim-ldm-link/
  DEFINITIONS SIM_LDM_NS3_VERSION="${sim_ldm_ns3_version}"
              SIM_LDM_NR_VERSION="${sim_ldm_nr_version}"
)
