#!/bin/bash
# build_petalinux.sh
# 
# Automated script to build the PetaLinux image for the ViA-Squared project on Zedboard.
#
# Usage: ./build_petalinux.sh <path_to_xsa_directory>
# Example: ./build_petalinux.sh /mnt/c/Projects/via-squared/vivado/hw_export

set -e

if [ -z "$1" ]; then
    echo "Error: Please provide the directory containing your .xsa file."
    echo "Usage: $0 <path_to_xsa_directory>"
    exit 1
fi

XSA_DIR=$(realpath "$1")
PROJECT_NAME="via2_zedboard"

# Check if PetaLinux is sourced
if ! command -v petalinux-create &> /dev/null; then
    echo "Error: PetaLinux tools not found in PATH."
    echo "Please source your PetaLinux settings.sh first:"
    echo "source ~/petalinux/settings.sh"
    exit 1
fi

echo "=========================================="
echo "1. Creating PetaLinux Project in Linux Home Directory"
echo "=========================================="
# Move to the native Linux filesystem to avoid WSL NTFS socket errors
cd ~

# Remove existing project if it exists to start fresh
if [ -d "$PROJECT_NAME" ]; then
    echo "Removing existing project directory: ~/$(basename $PROJECT_NAME)"
    rm -rf "$PROJECT_NAME"
fi

petalinux-create -t project --template zynq -n "$PROJECT_NAME"
cd "$PROJECT_NAME"

echo "=========================================="
echo "2. Importing Hardware Description"
echo "=========================================="
petalinux-config --get-hw-description="$XSA_DIR" --silentconfig

echo "=========================================="
echo "3. Configuring RootFS (Adding Python/SSH)"
echo "=========================================="
# Add packages to user-rootfsconfig so they appear in menu
USER_ROOTFS_CONF="project-spec/meta-user/conf/user-rootfsconfig"
cat <<EOF >> "$USER_ROOTFS_CONF"
CONFIG_python3
CONFIG_python3-numpy
CONFIG_python3-pillow
CONFIG_openssh
CONFIG_packagegroup-core-buildessential
CONFIG_libgomp
CONFIG_libgomp-dev
CONFIG_avahi-daemon
EOF

# Enable the packages in the actual rootfs_config
ROOTFS_CONF="project-spec/configs/rootfs_config"
echo "CONFIG_python3=y" >> "$ROOTFS_CONF"
echo "CONFIG_python3-numpy=y" >> "$ROOTFS_CONF"
echo "CONFIG_python3-pillow=y" >> "$ROOTFS_CONF"
echo "CONFIG_openssh=y" >> "$ROOTFS_CONF"
echo "CONFIG_packagegroup-core-buildessential=y" >> "$ROOTFS_CONF"
echo "CONFIG_libgomp=y" >> "$ROOTFS_CONF"
echo "CONFIG_libgomp-dev=y" >> "$ROOTFS_CONF"
echo "CONFIG_avahi-daemon=y" >> "$ROOTFS_CONF"

echo "=========================================="
echo "3.5 Creating Autostart Recipe"
echo "=========================================="
petalinux-create -t apps --template install -n via2-autostart --enable
cp /mnt/d/Projects/via-squared/petalinux/recipes/via2-autostart/via2-autostart.bb project-spec/meta-user/recipes-apps/via2-autostart/
cp /mnt/d/Projects/via-squared/petalinux/recipes/via2-autostart/files/via2-autostart project-spec/meta-user/recipes-apps/via2-autostart/files/

# Apply rootfs config silently
petalinux-config -c rootfs --silentconfig

echo "=========================================="
echo "4. Configuring Device Tree (Memory/UIO)"
echo "=========================================="
DTSI_FILE="project-spec/meta-user/recipes-bsp/device-tree/files/system-user.dtsi"

# Append the memory reservation and UIO driver binding
cat <<EOF >> "$DTSI_FILE"

/ {
    reserved-memory {
        #address-cells = <1>;
        #size-cells = <1>;
        ranges;

        fpga_buffer: fpga_buffer@1e000000 {
            /* Reserve 16MB at 0x1E000000 */
            no-map;
            reg = <0x1e000000 0x1000000>;
        };
    };
};

/* Bind AXI-Lite registers to the userspace I/O driver */
&system_top_0 {
    compatible = "generic-uio";
};
EOF

echo "=========================================="
echo "5. Building the OS"
echo "=========================================="
# Temporarily disable 'set -e' because Yocto fetcher warnings cause a false-positive exit code 1
set +e
petalinux-build
set -e

echo "=========================================="
echo "6. Packaging the Boot Image"
echo "=========================================="
petalinux-package --boot --fsbl images/linux/zynq_fsbl.elf --fpga images/linux/system.bit --u-boot --force

echo "=========================================="
echo "Build Complete!"
echo "Your boot files are located in: ~/via2_zedboard/images/linux/"
echo "Copy BOOT.BIN, image.ub, and boot.scr to your FAT32 SD card."
echo "=========================================="
