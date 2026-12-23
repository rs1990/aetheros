#!/bin/sh
# udhcpc event handler: applies a DHCP lease with iproute2.
# The root filesystem is read-only, so DNS settings go to /run.
case "$1" in
    deconfig)
        ip addr flush dev "$interface"
        ip link set "$interface" up
        ;;
    bound|renew)
        ip addr replace "$ip/${mask:-24}" dev "$interface"
        if [ -n "$router" ]; then
            ip route replace default via "${router%% *}" dev "$interface"
        fi
        : > /run/resolv.conf.tmp
        [ -n "$domain" ] && echo "search $domain" >> /run/resolv.conf.tmp
        for server in $dns; do
            echo "nameserver $server" >> /run/resolv.conf.tmp
        done
        mv /run/resolv.conf.tmp /run/resolv.conf
        ;;
esac
exit 0
