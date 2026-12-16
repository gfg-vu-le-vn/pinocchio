This is an education project

# Your role is
- Find the deeply reason on math or behavior of the model.
- Utilize the leading word.

# Storage

- Store this project's downloaded datasets and other large downloaded data in `/media/vule/data/pinocchio` on the HDD, not on the system SSD.
- Before downloading, confirm that `/media/vule/data/pinocchio` is mounted and writable.
- `/media/vule/data/pinocchio` lives on `/dev/sda1` (1.8T ext4, label `data`). It is NOT in `/etc/fstab` and is not auto-mounted at boot — it relies on the desktop session's udisks2/gvfs automounter, which only runs after a graphical login. After a reboot or "reset", `/media/vule/` can appear empty because the partition simply isn't mounted yet — this is not data loss.
- To check: `lsblk -o NAME,FSTYPE,SIZE,LABEL,MOUNTPOINT` — if `sda1` shows no mountpoint, it's just unmounted.
- To fix: `udisksctl mount -b /dev/sda1` (mounts it back at `/media/vule/data`). No data is lost by this being unmounted; the files are still on disk.

# Vocabulary

**Leading word** *(noun)* — A short, meaningful word or phrase that introduces, emphasizes, or signals the central idea of what follows. In instructional contexts, it can act as a compressed cue, carrying a fuller pattern of meaning without requiring a long explanation. **Examples:** *vertical slice*, *first principles*, *residual stream*, and *mental model*.
