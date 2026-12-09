#!/bin/sh
# Build chatrepl directly with a C++20 compiler.
#
#   ./build.sh              optimised build -> ./chatrepl
#   ./build.sh --debug      debug build with ASan and UBSan
#   ./build.sh --install    install to ${PREFIX:-$HOME/.local}/bin
#   ./build.sh --clean      remove the built executable

set -eu

cd "$(dirname "$0")"

cxx=${CXX:-c++}
install_binary=false
case "${1:-}" in
    "" | --release)
        set -- -O2 -DNDEBUG
        ;;
    --debug)
        set -- -O0 -g -fsanitize=address,undefined
        ;;
    --install)
        install_binary=true
        set -- -O2 -DNDEBUG
        ;;
    --clean)
        rm -f chatrepl
        exit 0
        ;;
    -h | --help)
        sed -n '2,7s/^# *//p' "$0"
        exit 0
        ;;
    *)
        echo "usage: $0 [--release|--debug|--install|--clean]" >&2
        exit 2
        ;;
esac

if [ -n "${CONDA_PREFIX:-}" ]; then
    export PKG_CONFIG_PATH="${PKG_CONFIG_PATH:+$PKG_CONFIG_PATH:}$CONDA_PREFIX/lib/pkgconfig"
fi

curl_cflags=$(pkg-config --cflags 'libcurl >= 7.85')
curl_libs=$(pkg-config --libs 'libcurl >= 7.85')
readline_cflags=$(pkg-config --cflags readline 2>/dev/null || :)
readline_libs=$(pkg-config --libs readline 2>/dev/null || printf '%s\n' -lreadline)
if [ -n "${CONDA_PREFIX:-}" ] && [ "$(pkg-config --variable=libdir libcurl)" = "$CONDA_PREFIX/lib" ]; then
    set -- "$@" "-Wl,-rpath,$CONDA_PREFIX/lib"
fi

set -x
"$cxx" -std=c++20 -Wall -Wextra -pthread -Ivendor "$@" ${CPPFLAGS:-} ${CXXFLAGS:-} \
    $curl_cflags $readline_cflags main.cpp -o chatrepl ${LDFLAGS:-} $curl_libs $readline_libs
{ set +x; } 2>/dev/null

if [ "$install_binary" = true ]; then
    bin_dir=${PREFIX:-$HOME/.local}/bin
    mkdir -p "$bin_dir"
    install -m 755 chatrepl "$bin_dir/chatrepl"
    echo "Installed $bin_dir/chatrepl"
fi
