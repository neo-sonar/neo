add_library(neosonar.compiler_warnings INTERFACE)
add_library(neosonar::compiler_warnings ALIAS neosonar.compiler_warnings)

if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    target_compile_options(neosonar.compiler_warnings INTERFACE "/W4")
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(neosonar.compiler_warnings
        INTERFACE
            "-Wall"
            "-Wextra"
            "-Wpedantic"

            "-Wcast-align"
            "-Wcast-qual"
            "-Wconversion"
            "-Wdisabled-optimization"
            "-Wdouble-promotion"
            "-Wformat=2"
            "-Wmissing-declarations"
            "-Woverloaded-virtual"
            "-Wredundant-decls"
            "-Wreorder"
            "-Wshadow"
            "-Wsign-compare"
            "-Wsign-conversion"
            "-Wsign-promo"
            "-Wstrict-aliasing"
            "-Wstrict-null-sentinel"
            "-Wstrict-overflow=1"
            "-Wswitch-enum"
            "-Wtrampolines"
            "-Wuninitialized"
            "-Wunreachable-code"
            "-Wunused-parameter"
            "-Wvector-operation-performance"
            "-Wzero-as-null-pointer-constant"

            "-Wno-switch-enum"
    )
elseif(CMAKE_CXX_COMPILER_ID MATCHES "AppleClang|Clang")
    target_compile_options(neosonar.compiler_warnings
        INTERFACE
            "-Weverything"
            "-Wno-unknown-warning-option"

            "-Wno-c++20-compat"
            "-Wno-c++98-compat-extra-semi"
            "-Wno-c++98-compat-pedantic"
            "-Wno-c2y-extensions"
            "-Wno-ctad-maybe-unsupported"
            "-Wno-double-promotion"
            "-Wno-float-equal"
            "-Wno-lifetime-safety-cross-tu-suggestions"
            "-Wno-lifetime-safety-experimental-field-origin-escape"
            "-Wno-lifetime-safety-experimental-invalidation"
            "-Wno-lifetime-safety-intra-tu-suggestions"
            "-Wno-lifetime-safety-invalidation"
            "-Wno-padded"
            "-Wno-switch-default"
            "-Wno-switch-enum"
            "-Wno-unsafe-buffer-usage"
            "-Wno-unused-member-function"
    )
    if(WIN32)
        target_compile_options(neosonar.compiler_warnings
            INTERFACE
                "-Wno-unknown-attributes" # Warns for [[no_unique_address]] being ignored for ABI reasons
        )
    endif()
endif()
