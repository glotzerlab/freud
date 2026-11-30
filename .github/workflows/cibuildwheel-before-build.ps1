$PACKAGE_DIR = $args[0]

cd "${PACKAGE_DIR}"
$TBB_VERSION = "2022.2.0"
$TBB_ZIP = "v${TBB_VERSION}.zip"
Invoke-WebRequest -Uri "https://github.com/uxlfoundation/oneTBB/archive/refs/tags/${TBB_ZIP}" -OutFile "${PACKAGE_DIR}/${TBB_ZIP}"
Expand-Archive -Path "${PACKAGE_DIR}/${TBB_ZIP}" -DestinationPath "${PACKAGE_DIR}"
ls

# Move to a hard-coded path (defined by CIBW_ENVIRONMENT)
mv "oneTBB-${TBB_VERSION}" "${PACKAGE_DIR}/tbb"
cd "${PACKAGE_DIR}/tbb"
mkdir -p build
cd build
cmake ../ -DTBB_TEST=OFF -DTBB_STRICT=OFF
cmake --build . -j --config Release
cmake --install . --config Release
