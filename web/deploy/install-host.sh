#!/bin/sh
# Run as root on the target Debian VM, from a copy of this directory.
set -eu
cd "$(dirname "$0")"
if ! id skyjo >/dev/null 2>&1; then
    groupadd --gid 14567 skyjo
    useradd --uid 14567 --gid skyjo --no-create-home --shell /usr/sbin/nologin skyjo
fi
test "$(id -u skyjo)" = 14567
test "$(id -g skyjo)" = 14567
install -d -m 0750 -o skyjo -g skyjo /var/lib/skyjo
install -d -m 0700 /etc/skyjo
install -d -m 0755 /opt/skyjo/bin
install -m 0644 backup.py /opt/skyjo/bin/backup.py
install -m 0644 skyjo.service skyjo-backup.service skyjo-backup.timer /etc/systemd/system/
install -m 0644 apache.conf /etc/apache2/sites-available/skyjo.conf
a2enmod proxy proxy_http rewrite headers ssl >/dev/null
a2ensite skyjo >/dev/null
apache2ctl configtest
systemctl reload apache2
install -d /etc/letsencrypt/renewal-hooks/deploy
printf '%s\n' '#!/bin/sh' 'systemctl reload apache2' > /etc/letsencrypt/renewal-hooks/deploy/skyjo-apache
chmod 755 /etc/letsencrypt/renewal-hooks/deploy/skyjo-apache
systemctl daemon-reload
