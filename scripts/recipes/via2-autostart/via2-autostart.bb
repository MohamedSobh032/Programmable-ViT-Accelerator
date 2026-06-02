SUMMARY = "via2-autostart startup script"
SECTION = "PETALINUX/apps"
LICENSE = "MIT"
LIC_FILES_CHKSUM = "file://${COMMON_LICENSE_DIR}/MIT;md5=0835ade698e0bcf8506ecda2f7b4f302"

SRC_URI = "file://via2-autostart"

S = "${WORKDIR}"

inherit update-rc.d

INITSCRIPT_NAME = "via2-autostart"
INITSCRIPT_PARAMS = "start 99 5 2 . stop 20 0 1 6 ."

do_install() {
    install -d ${D}${sysconfdir}/init.d
    install -m 0755 ${S}/via2-autostart ${D}${sysconfdir}/init.d/via2-autostart
}
