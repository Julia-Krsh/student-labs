import psutil

def system_snapshot():
    vm = psutil.virtual_memory()
    return {
        "cpu_percent": psutil.cpu_percent(interval=0.2),
        "ram_total_gb": round(vm.total / 1024**3, 2),
        "ram_used_gb": round((vm.total - vm.available) / 1024**3, 2),
        "ram_percent": vm.percent,
    }


