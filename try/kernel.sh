uv sync --frozen --quiet --no-install-project
make native-lint > build-lint.log 2>&1; echo "make native-lint: exit $?"; grep -v "warnings generated\|Suppressed\|Use -header" build-lint.log | tail -150
make native > build-native.log 2>&1; status=$?; tail -60 build-native.log; echo "make native: exit $status"
