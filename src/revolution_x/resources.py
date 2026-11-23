"""Native macOS resource observations; no package installation or privileged calls."""
import os
import re
import subprocess


def snapshot():
    vm = subprocess.check_output(['/usr/bin/vm_stat'], text=True)
    page = int(re.search(r'page size of (\d+) bytes', vm).group(1))
    counts = {k.strip():int(v) for k,v in re.findall(r'^([^:\n]+):\s+(\d+)\.',vm,re.M)}
    reclaimable = sum(counts.get(k,0) for k in ('Pages free','Pages inactive','Pages speculative'))*page
    swap = subprocess.check_output(['/usr/sbin/sysctl','-n','vm.swapusage'], text=True)
    used = re.search(r'used =\s*([\d.]+)([MGT])',swap)
    swap_bytes = int(float(used.group(1))*{'M':2**20,'G':2**30,'T':2**40}[used.group(2)])
    rss = int(subprocess.check_output(['/bin/ps','-o','rss=','-p',str(os.getpid())],text=True).strip())*1024
    return {'rss_bytes':rss,'host_available_bytes':reclaimable,
            'host_swap_used_bytes':swap_bytes,
            'available_method':'vm_stat (free + inactive + speculative) * page_size; reclaimable estimate'}
