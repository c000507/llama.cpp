# - Try to find the NUMA library
#
# Once done this will define
#
#  Numa_FOUND - system has NUMA
#  Numa_INCLUDE_DIRS - the NUMA include directory
#  Numa_LIBRARIES - Link these to use NUMA
#  Numa::Numa - Imported target for NUMA

find_path(Numa_INCLUDE_DIR numa.h)
find_library(Numa_LIBRARY NAMES numa)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(Numa
    FOUND_VAR Numa_FOUND
    REQUIRED_VARS Numa_LIBRARY Numa_INCLUDE_DIR
)

if(Numa_FOUND)
    set(Numa_LIBRARIES ${Numa_LIBRARY})
    set(Numa_INCLUDE_DIRS ${Numa_INCLUDE_DIR})

    if(NOT TARGET Numa::Numa)
        add_library(Numa::Numa UNKNOWN IMPORTED)
        set_target_properties(Numa::Numa PROPERTIES
            IMPORTED_LOCATION "${Numa_LIBRARIES}"
            INTERFACE_INCLUDE_DIRECTORIES "${Numa_INCLUDE_DIRS}")
    endif()
endif()

mark_as_advanced(Numa_INCLUDE_DIR Numa_LIBRARY)
