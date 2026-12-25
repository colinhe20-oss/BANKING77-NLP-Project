"""One read-only CV2026 probe. OpenSSH owns the terminal and password input."""
import ctypes, subprocess, os, sys, time, datetime
from pathlib import Path

cmd = """date -Is; hostname; pwd; id -un
if test -s /etc/motd;then head -60 /etc/motd;fi
for f in "$HOME/AGENTS.md" "$HOME/README.md"; do if test -f "$f";then head -50 "$f";fi;done
nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.free,utilization.gpu,power.draw,driver_version --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,used_gpu_memory --format=csv
df -h "$HOME" "$HOME/data" "$HOME/data1"
command -v quota >/dev/null && quota -s
for p in squeue qstat sbatch python3 conda;do command -v "$p";done
if command -v squeue >/dev/null;then squeue -u "$USER";fi
free -h; true"""
root=Path(__file__).resolve().parents[1]
config=Path(sys.argv[1]).resolve(strict=True)
title='NLP BANKING77 | CV2026 GPU check'
ctypes.windll.kernel32.SetConsoleTitleW(title)
print('仅检查 cv2026 显卡、资源与使用说明。请在 password 提示后输入训练机口令并按回车。')
print('输入由本机 OpenSSH 处理，不会显示或保存口令。此窗口不影响其他 SSH 会话。',flush=True)
ssh=Path(os.environ['SystemRoot'])/'System32/OpenSSH/ssh.exe'
res=subprocess.run([str(ssh),'-T','-F',config.as_posix(),'-o','ConnectTimeout=15','-o','NumberOfPasswordPrompts=3',
    '-o','StrictHostKeyChecking=yes','cv2026',cmd],stdout=subprocess.PIPE)
out=root/'logs'/('cv_probe_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'.txt')
out.write_bytes(f'status={res.returncode}\n'.encode()+res.stdout)
print(res.stdout.decode('utf-8','replace'),flush=True)
print('检查完成，窗口将自动关闭。' if not res.returncode else '连接未成功，窗口将自动关闭。',flush=True)
time.sleep(4)
