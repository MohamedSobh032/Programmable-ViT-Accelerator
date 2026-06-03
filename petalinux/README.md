# PetaLinux Custom OS Build Instructions for Zedboard

This document serves as a complete reference guide for building a custom, bootable PetaLinux operating system from scratch for the Zedboard™, tailored to run our Python-based hardware accelerator inference application locally.

## Prerequisites

- **Host OS:** Windows running WSL (Ubuntu recommended).
- **Toolchain:** PetaLinux 2025.2 installed on your WSL environment (requires installing the necessary Xilinx SDK toolchain and resolving Linux dependencies).
- **Hardware Export:** Your Vivado hardware project with the Bitstream generated and exported as a `.xsa` (Xilinx Shell Architecture) file.

---

## Build Process

### Step 0: PetaLinux Installation (WSL)
Before you can create the project, you must have the PetaLinux tools installed on your Linux environment. Since PetaLinux requires Xilinx authentication, you cannot download it directly via `wget`.

1. **Download Installer:** Download the PetaLinux 2025.2 installer (`.run` file) from the [Xilinx Downloads Website](https://www.xilinx.com/support/download/index.html/content/xilinx/en/downloadNav/embedded-design-tools.html) and move it into your WSL file system.
2. **Install Dependencies:** PetaLinux requires a host of standard Linux build tools. In your WSL Ubuntu terminal, run:
   ```bash
   sudo apt-get update
   sudo apt-get install -y gcc git make net-tools libncurses5-dev tftpd zlib1g-dev libssl-dev flex bison libselinux1 gnupg wget diffstat chrpath socat xterm autoconf libtool tar unzip texinfo zlib1g-dev gcc-multilib build-essential libsdl1.2-dev libglib2.0-dev zlib1g:i386 screen pax gzip
   ```
   *(Note: resolving dependency hell may require tweaking this list based on your specific Ubuntu version).*
3. **Run Installer:** Create an installation directory and run the installer as a standard user (do not use `sudo` for this step):
   ```bash
   mkdir -p ~/petalinux
   chmod +x petalinux-v2025.2-final-installer.run
   ./petalinux-v2025.2-final-installer.run --dir ~/petalinux
   ```
4. Accept all the license agreements when prompted.

### Step 1: Project Creation (WSL)
Initialize the base PetaLinux project and link it to your exported hardware description.

> [!CAUTION]
> **WSL Filesystem Requirement:** You MUST create and build your PetaLinux project in the native Linux filesystem (e.g., your home directory `~/`). If you attempt to build it in a mounted Windows drive (like `/mnt/c/` or `/mnt/d/`), the Bitbake server will crash with an `OSError: [Errno 95] Operation not supported` because NTFS mounts do not support Unix domain sockets.

1. Open your WSL Ubuntu terminal.
2. Source the PetaLinux environment:
   ```bash
   source /path/to/petalinux/settings.sh
   ```
3. Move to your Linux home directory and create a new project targeting the Zynq architecture:
   ```bash
   cd ~
   petalinux-create -t project --template zynq -n via2_zedboard
   ```
4. Move into the project directory and import the hardware description (`.xsa`):
   ```bash
   cd via2_zedboard
   petalinux-config --get-hw-description=/mnt/c/path/to/your/xsa/folder
   ```

### Step 2: Root Filesystem Configuration
To run our application natively on the board, Python and its core math/image processing libraries must be baked directly into the OS.
To run our application natively on the board, Python and its core math/image processing libraries must be baked directly into the OS. Because these specific packages do not appear in the configuration menu by default, we must inject them manually.
1. Open your project's user rootfs configuration file:
   `project-spec/meta-user/conf/user-rootfsconfig`
2. Add the following lines to the bottom of the file:
   ```text
   CONFIG_python3
   CONFIG_python3-numpy
   CONFIG_python3-pillow
   CONFIG_openssh
   CONFIG_packagegroup-core-buildessential
   CONFIG_libgomp
   CONFIG_libgomp-dev
   ```
3. Now, launch the RootFS configuration menu:
   ```bash
   petalinux-config -c rootfs
   ```
4. Navigate to **user packages** and enable all the packages you just added (they will now appear with `[*]` boxes).
5. Save and exit the configuration.

### Step 3: Device Tree Modifications & Memory Safety
To safely expose the FPGA to Python via memory-mapped I/O, the device tree must be manually updated.

1. Open the user device tree file:
   `project-spec/meta-user/recipes-bsp/device-tree/files/system-user.dtsi`
2. Paste the following configuration at the bottom of the file to reserve 16MB of RAM and bind the AXI registers to the UIO driver:
   ```dts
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
   ```

> [!WARNING]
> **Bootloader Conflict** The U-Boot bootloader is hardcoded to load the Linux kernel (`image.ub`) at that `0x10000000`. U-Boot detected the reservation and halted the boot process with the error: `** Reading file would overwrite reserved memory **`.
> 
> **The Fix:** Ensure the reserved block is mapped to **`0x1E000000`** as shown above. This places our 16MB buffer safely near the top of the board's 512MB RAM, completely avoiding the kernel load area.

### Step 4: Backend Autostart Integration (Optional)
To have the `via2-backend` daemon automatically launch on boot, you must bake an initialization script into the OS (because the `minimal` root filesystem runs entirely from RAM and is wiped on every reboot).

1. Create a custom PetaLinux application recipe:
   ```bash
   petalinux-create -t apps --template install -n via2-autostart --enable
   ```
2. Replace the generated `via2-autostart.bb` recipe and the `files/via2-autostart` SysVinit script with your custom logic. The script should dynamically locate the SD card mount point (e.g., `/mnt` or `/run/media/mmcblk0p1`) and launch your `run_zedboard_backend.sh` in the background.
*(Note: If you use the automated `build_petalinux.sh` script, it handles this step automatically by copying the pre-written recipes from your Windows project directory).*


### Step 5: OS Compilation
With the configuration finalized, compile the kernel, bootloader, and root filesystem from source.

1. Run the build command (will take some time):
   ```bash
   petalinux-build
   ```

### Step 6: Packaging the Boot Image
Stitch the First Stage Bootloader (FSBL), the FPGA bitstream, and U-Boot into the final bootable binary.

1. Run the packaging command:
   ```bash
   petalinux-package --boot --fsbl images/linux/zynq_fsbl.elf --fpga images/linux/system.bit --u-boot --force
   ```

---

### Optional: 
You can run `./build_petalinux.sh <path_to_xsa_directory>` instead of following each step (starting from Step 1).

## Deployment

To deploy the new OS to your Zedboard:
1. Format a MicroSD card as **FAT32**.
2. Run the following command from the root of the `via-squared` project to gather the OS, application, and model files:
   ```bash
   bash petalinux/generate_sd_card.sh
   ```
3. Copy all the contents from the newly created `sd_card/` directory directly to the root of your formatted MicroSD card.
4. Insert the SD card into the Zedboard, power it on, and it will automatically program the FPGA and boot into your custom Linux environment!
