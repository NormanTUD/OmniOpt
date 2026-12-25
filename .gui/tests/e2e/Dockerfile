FROM php:8.3-apache-bookworm

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl xvfb x11vnc novnc websockify \
    nodejs npm libonig-dev build-essential autoconf pkg-config re2c \
    libzip-dev libsixel-bin unzip libsqlite3-dev libpng-dev libjpeg62-turbo-dev libfreetype6-dev \
    libnss3 libnspr4 libatk1.0-0 libatk-bridge2.0-0 libcups2 libdrm2 \
    libxkbcommon0 libxcomposite1 libxdamage1 libxfixes3 libxrandr2 libgbm1 \
    libpango-1.0-0 libcairo2 libasound2 libgtk-3-0 libdbus-1-3 libexpat1 \
    libx11-6 libx11-xcb1 libxcb1 libxcb-dri3-0 libxext6 libxi6 libxtst6 \
    fonts-liberation xdg-utils \
    && rm -rf /var/lib/apt/lists/*

RUN docker-php-ext-configure gd --with-jpeg --with-freetype \
    && docker-php-ext-install -j"$(nproc)" gd zip \
    && pecl install xdebug \
    && docker-php-ext-enable xdebug

RUN a2enmod rewrite headers \
    && (a2dismod alias || true) \
    && (sed -ri 's#^(\s*Alias\s+/icons/)\s+.*#\1 "/var/www/html/icons/"#' /etc/apache2/mods-enabled/alias.conf /etc/apache2/mods-available/alias.conf 2>/dev/null || true) \
    && sed -ri 's/AllowOverride None/AllowOverride All/g' /etc/apache2/apache2.conf \
    && printf '%s\n' 'ServerName localhost' 'ServerTokens Prod' 'ServerSignature Off' 'TraceEnable Off' >> /etc/apache2/apache2.conf

COPY tests/e2e/package.json /var/www/html/tests/e2e/package.json
WORKDIR /var/www/html
RUN cd tests/e2e && npm install --no-audit --no-fund \
    && npx playwright install chromium

COPY . /var/www/html

RUN printf 'auto_prepend_file=/var/www/html/tests/e2e/php_coverage_bootstrap.php\nxdebug.mode=coverage\n' > /usr/local/etc/php/conf.d/zz-e2e.ini \
    && printf 'expose_php=Off\n' > /usr/local/etc/php/conf.d/zz-hardening.ini \
    && printf 'PassEnv OMNIOPT_E2E_MODE OMNIOPT_E2E_COVERAGE_DIR XDEBUG_MODE\n' > /etc/apache2/conf-available/e2e.conf \
    && a2enconf e2e

COPY tests/e2e/docker-entrypoint.sh /usr/local/bin/omniopt-e2e-entrypoint
RUN chmod +x /usr/local/bin/omniopt-e2e-entrypoint

ENTRYPOINT ["/usr/local/bin/omniopt-e2e-entrypoint"]
