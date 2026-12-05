#!/bin/bash

if [ -f "make-ctypes.sh" ]; then
    echo "In scripts directory"
    cd ..
elif [[ -f "makefile" && -f "LICENSE" ]]; then
    echo "In root directory"
else
    echo "Unable to determine location. Please run this script from the root or scripts directory."
    exit 1
fi

path=$PWD

docker run --rm --platform linux/amd64 -v "${path}":/src:ro -v "${path}/python/src/radarkit":/out \
    python bash -c 'set -e; apt-get update -qq && apt-get install -y -qq bc libfftw3-dev libnetcdf-dev libssl-dev libarchive-dev > /dev/null; pip install -q -U pip ctypesgen; mkdir /build; tar -C /src --exclude=./objects --exclude=./data --exclude="*.so" --exclude="*.a" -cf - . | tar -C /build -xf -; cd /build && make ctypes; cp python/src/radarkit/_ctypes_.py /out/; sha1sum /out/_ctypes_.py'
