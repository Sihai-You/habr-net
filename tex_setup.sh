#!/usr/bin/env bash
set -e
export DEBIAN_FRONTEND=noninteractive
echo 'SitonHoly@20251205' | sudo -S apt-get update > /data/HABR/tex_setup.log 2>&1
echo 'SitonHoly@20251205' | sudo -S apt-get install -y \
    texlive-latex-base texlive-latex-recommended texlive-fonts-recommended \
    texlive-latex-extra texlive-pictures >> /data/HABR/tex_setup.log 2>&1
echo "TEX DONE" >> /data/HABR/tex_setup.log
