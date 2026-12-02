#!/usr/bin/env bash
# Downloads the ONNX Runtime shared library for `make onnxruntime-download`.
#
# Usage: download_onnxruntime.sh VERSION ORT_DIR ARCHIVE LIB_FILE
#
# Installs ORT_DIR/<ARCHIVE without extension>/{lib,include} and succeeds only once LIB_FILE (a
# path under that directory's lib/) exists. Everything is fetched and checked in a temporary
# directory and moved into place last, so an interrupted or failed download never leaves a
# directory that a later run, or a CI cache of target/, takes for a complete install. A stamp
# file records the version; without it the install is redone.
#
# Sources, tried in the order of ORT_SOURCES (default "github nuget"):
#   github  the release archive from ORT_BASE. curl -f turns an error page into a failure.
#   nuget   the Microsoft.ML.OnnxRuntime package from nuget.org, checked against
#           ORT_NUGET_SHA512 (the package hash nuget.org publishes) and laid out like the
#           release archive. It has no macOS x86_64 library.
set -euo pipefail

version=$1
ort_dir=$2
archive=$3
lib_file=$4

name=${archive%.zip}
name=${name%.tgz}
name=${name%.tar.gz}
dest="$ort_dir/$name"
stamp="$dest/.rustnn-onnxruntime"
lib_name=$(basename "$lib_file")
sources=${ORT_SOURCES:-github nuget}
ort_base=${ORT_BASE:-https://github.com/microsoft/onnxruntime/releases/download/v$version}
nuget_url=${ORT_NUGET_URL:-https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$version/microsoft.ml.onnxruntime.$version.nupkg}
nuget_sha512=${ORT_NUGET_SHA512:-}

if [ -f "$lib_file" ] && [ -f "$stamp" ] && grep -qx "version=$version" "$stamp"; then
    echo "ONNX Runtime $version already installed at $dest ($(grep '^source=' "$stamp"))"
    exit 0
fi

mkdir -p "$ort_dir"
tmp=$(mktemp -d "$ort_dir/download.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

# Retries here rather than with curl --retry: curl 8.14.1 (macOS 26) exits 0 after a 404 when
# --fail and --retry are combined. The final HTTP status is checked as well as the exit code.
fetch() {
    local attempt code
    for attempt in 1 2 3; do
        if code=$(curl -fsSL --connect-timeout 30 -w '%{http_code}' -o "$2" "$1") &&
            [ "$code" = 200 ]; then
            return 0
        fi
        rm -f "$2"
        echo "Download of $1 failed (HTTP ${code:-none}), attempt $attempt of 3" >&2
        case "$code" in 4??) return 1 ;; esac
        sleep $((attempt * 5))
    done
    return 1
}

sha512_of() {
    if command -v sha512sum >/dev/null 2>&1; then
        sha512sum "$1" | cut -d' ' -f1
    else
        shasum -a 512 "$1" | cut -d' ' -f1
    fi
}

from_github() {
    local work="$tmp/github"
    rm -rf "$work"
    mkdir -p "$work" || return 1
    fetch "$ort_base/$archive" "$work/$archive" || return 1
    case "$archive" in
        *.zip) unzip -q "$work/$archive" -d "$work/out" || return 1 ;;
        *) mkdir -p "$work/out" && tar -xzf "$work/$archive" -C "$work/out" || return 1 ;;
    esac
    [ -f "$work/out/$name/lib/$lib_name" ] || {
        echo "The archive from $ort_base has no lib/$lib_name" >&2
        return 1
    }
    mv "$work/out/$name" "$tmp/install"
}

# The NuGet runtime identifier for the release archive this platform uses.
nuget_rid() {
    case "$name" in
        onnxruntime-linux-x64-*) echo linux-x64 ;;
        onnxruntime-linux-aarch64-*) echo linux-arm64 ;;
        onnxruntime-osx-arm64-*) echo osx-arm64 ;;
        onnxruntime-win-x64-*) echo win-x64 ;;
        *) return 1 ;;
    esac
}

from_nuget() {
    local rid work native out
    rid=$(nuget_rid) || {
        echo "The NuGet package has no library for $name" >&2
        return 1
    }
    [ -n "$nuget_sha512" ] || {
        echo "ORT_NUGET_SHA512 is not set for ONNX Runtime $version; refusing an unchecked package" >&2
        return 1
    }
    work="$tmp/nuget"
    rm -rf "$work"
    mkdir -p "$work" || return 1
    fetch "$nuget_url" "$work/package.nupkg" || return 1
    local actual
    actual=$(sha512_of "$work/package.nupkg")
    [ "$actual" = "$nuget_sha512" ] || {
        echo "SHA-512 mismatch for $nuget_url: expected $nuget_sha512, got $actual" >&2
        return 1
    }
    unzip -q "$work/package.nupkg" "runtimes/$rid/native/*" "build/native/include/*" -d "$work/pkg" ||
        return 1
    native="$work/pkg/runtimes/$rid/native"
    out="$work/out"
    # Run as the left side of `&&`, this function does not stop at a failure by itself.
    mkdir -p "$out/lib" || return 1
    mv "$work/pkg/build/native/include" "$out/include" || return 1
    # The release archive's file names, which ORT_DYLIB_FILE and LD_LIBRARY_PATH users expect.
    case "$rid" in
        linux-*)
            cp "$native/libonnxruntime.so" "$out/lib/libonnxruntime.so.$version" &&
                ln -s "libonnxruntime.so.$version" "$out/lib/libonnxruntime.so.1" &&
                ln -s libonnxruntime.so.1 "$out/lib/libonnxruntime.so" &&
                cp "$native/libonnxruntime_providers_shared.so" "$out/lib/" || return 1
            ;;
        osx-*)
            cp "$native/libonnxruntime.dylib" "$out/lib/libonnxruntime.$version.dylib" &&
                ln -s "libonnxruntime.$version.dylib" "$out/lib/libonnxruntime.1.dylib" &&
                ln -s "libonnxruntime.$version.dylib" "$out/lib/libonnxruntime.dylib" || return 1
            ;;
        win-*)
            cp "$native"/onnxruntime*.dll "$native"/onnxruntime*.lib "$out/lib/" || return 1
            ;;
    esac
    [ -f "$out/lib/$lib_name" ] || {
        echo "The NuGet package has no runtimes/$rid library for lib/$lib_name" >&2
        return 1
    }
    mv "$out" "$tmp/install"
}

source_used=
for source in $sources; do
    echo "Downloading ONNX Runtime $version from $source..."
    case "$source" in
        github) from_github && source_used=$source ;;
        nuget) from_nuget && source_used=$source ;;
        *) echo "Unknown ONNX Runtime source '$source' in ORT_SOURCES" >&2 ;;
    esac
    [ -n "$source_used" ] && break
    echo "ONNX Runtime $version is not available from $source" >&2
done

if [ -z "$source_used" ]; then
    echo "error: could not download ONNX Runtime $version from any of: $sources" >&2
    exit 1
fi

printf 'version=%s\nsource=%s\n' "$version" "$source_used" >"$tmp/install/.rustnn-onnxruntime"
rm -rf "$dest"
mv "$tmp/install" "$dest"
echo "[OK] ONNX Runtime $version installed at $dest from $source_used"
