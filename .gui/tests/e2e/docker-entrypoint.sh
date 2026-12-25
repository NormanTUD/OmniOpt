#!/bin/bash
set -euo pipefail

mkdir -p /var/www/html/e2e-artifacts/php-coverage /var/www/html/e2e-artifacts/js-coverage
mkdir -p /var/www/html/tests/e2e/generated /var/www/html/shares /var/www/html/stats

# The app reads .tools from the parent of the document root.
mkdir -p /var/www/.tools

chown -R www-data:www-data /var/www/html/shares /var/www/html/stats /var/www/html/e2e-artifacts /var/www/html/tests/e2e/generated /var/www/.tools
chmod -R u+rwX,g+rwX /var/www/html/shares /var/www/html/stats /var/www/html/e2e-artifacts /var/www/html/tests/e2e/generated /var/www/.tools
chmod 0755 /var/www/html/shares

XDEBUG_MODE=off php /var/www/html/tests/e2e/seed_e2e.php
chown -R www-data:www-data /var/www/.tools

export OMNIOPT_E2E_MODE=1
export OMNIOPT_E2E_COVERAGE_DIR=/var/www/html/e2e-artifacts/php-coverage
export E2E_JS_COVERAGE_DIR=/var/www/html/e2e-artifacts/js-coverage
export E2E_HTML_REPORT=/var/www/html/e2e-artifacts/playwright-report
export E2E_OUTPUT_DIR=/var/www/html/e2e-artifacts/playwright-artifacts
export E2E_JSON_REPORT=/var/www/html/e2e-artifacts/playwright-report.json
export E2E_BASE_URL=http://127.0.0.1
export XDEBUG_MODE=coverage
chmod -R a+rwX /var/www/html/e2e-artifacts /var/www/html/tests/e2e/generated

if [ "${E2E_HEADED:-0}" = "1" ]; then
	export DISPLAY=:99
	Xvfb :99 -screen 0 1600x1100x24 -ac >/tmp/xvfb.log 2>&1 &
	sleep 1
	x11vnc -display :99 -forever -shared -nopw -listen 127.0.0.1 -rfbport 5900 >/tmp/x11vnc.log 2>&1 &
	websockify --web /usr/share/novnc 6080 127.0.0.1:5900 >/tmp/websockify.log 2>&1 &
	echo "Headed browser view: http://localhost:${E2E_HOST_VNC_PORT:-6080}/vnc.html?autoconnect=1&resize=scale"
fi

apache2-foreground >/tmp/apache.log 2>&1 &
for i in $(seq 1 60); do
	if curl -fsS http://127.0.0.1/index.php >/dev/null 2>&1; then break; fi
	sleep 1
done

cd /var/www/html/tests/e2e
set +e
npx playwright test "$@"
STATUS=$?
set -e

php /var/www/html/tests/coverage/report.php \
	--dir="$OMNIOPT_E2E_COVERAGE_DIR" \
	--summary=/var/www/html/e2e-artifacts/e2e-php-coverage-summary.md \
	--html=/var/www/html/e2e-artifacts/e2e-php-html/index.html \
	--json=/var/www/html/e2e-artifacts/e2e-php-coverage.json || true

node js-coverage-report.mjs \
	--dir="$E2E_JS_COVERAGE_DIR" \
	--summary=/var/www/html/e2e-artifacts/js-coverage-summary.md \
	--json=/var/www/html/e2e-artifacts/js-coverage.json || true

if [ -f /var/www/html/e2e-artifacts/e2e-php-coverage-summary.md ]; then cat /var/www/html/e2e-artifacts/e2e-php-coverage-summary.md; fi
if [ -f /var/www/html/e2e-artifacts/js-coverage-summary.md ]; then cat /var/www/html/e2e-artifacts/js-coverage-summary.md; fi

if [ -d /out ]; then
	mkdir -p /out
	cp -r /var/www/html/e2e-artifacts/. /out/
fi

if [ "$STATUS" -ne 0 ]; then
	echo "--- Apache log (tail) ---"
	tail -100 /tmp/apache.log || true
	if [ "${E2E_HEADED:-0}" = "1" ]; then
		echo "--- Xvfb/x11vnc/websockify logs ---"
		tail -40 /tmp/xvfb.log /tmp/x11vnc.log /tmp/websockify.log 2>/dev/null || true
	fi
fi
exit "$STATUS"
