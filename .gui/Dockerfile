FROM php:8.2-apache

RUN apt-get update && apt-get install -y \
    libzip-dev \
    zip \
    libsixel-bin \
    unzip \
    libonig-dev \
    libsqlite3-dev \
    libpng-dev \
    libjpeg62-turbo-dev \
    libfreetype6-dev \
    && docker-php-ext-configure gd --with-jpeg --with-freetype \
    && docker-php-ext-install zip mbstring gd sqlite3 pdo_sqlite

RUN a2enmod rewrite headers

RUN echo '<Directory /var/www/html>\n\
    Options -Indexes +FollowSymLinks\n\
    AllowOverride All\n\
    Require all granted\n\
</Directory>' > /etc/apache2/conf-available/custom.conf \
    && a2enconf custom

WORKDIR /var/www/html

# Wichtig: COPY erst jetzt!
COPY --chown=www-data:www-data . /var/www/html/

# Alternativ, falls --chown nicht geht:
# COPY . /var/www/html/
# RUN chown -R www-data:www-data /var/www/html

# Dateirechte
RUN find /var/www/html -type d -exec chmod 755 {} \; && \
    find /var/www/html -type f -exec chmod 644 {} \;

RUN printf '%s\n' \
    'ServerName localhost' \
    'ServerTokens Prod' \
    'ServerSignature Off' \
    '<FilesMatch "(^\\.|\\.(db|sqlite|sqlite3|ini|md5|sha256|log)$)">' \
    '    Require all denied' \
    '</FilesMatch>' >> /etc/apache2/apache2.conf

COPY php.ini /usr/local/etc/php/conf.d/custom-uploads.ini
