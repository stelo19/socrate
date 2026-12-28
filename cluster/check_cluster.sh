#!/usr/bin/env bash
# Read-only checks on the login node. Changes nothing, starts no job, uses no GPU.
# Run on the cluster:  bash check_cluster.sh > cluster_check.txt 2>&1
echo "== host / user";     hostname; whoami; date
echo "== OS";              cat /etc/os-release 2>/dev/null | head -2
echo "== disk (home, scratch)"; df -h "$HOME" 2>/dev/null; df -h "/scratches/$USER" 2>/dev/null || echo "no /scratches/$USER"
echo "== quota";           (quota -s 2>/dev/null || echo "quota command not available")
echo "== Slurm partitions"; (sinfo -o "%P %a %l %D %G" 2>/dev/null || echo "sinfo not available")
echo "== my Slurm account"; (sacctmgr -n show assoc user="$USER" format=account,partition,qos 2>/dev/null || echo "sacctmgr not available")
echo "== modules";         (source /usr/share/Modules/init/bash 2>/dev/null && module avail 2>&1 | grep -i -E "python|cuda|conda" | head -20) || echo "no modules"
echo "== python";          (python3 --version; which python3) 2>&1
echo "== GPU on login node (expected: none)"; (nvidia-smi -L 2>/dev/null || echo "no nvidia-smi here")
echo "== usage rules / motd"; ls /etc/motd* 2>/dev/null && head -40 /etc/motd 2>/dev/null
