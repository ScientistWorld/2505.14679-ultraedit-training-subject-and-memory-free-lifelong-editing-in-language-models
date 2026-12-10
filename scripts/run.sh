#!/bin/bash
# Hardening verification job (see HARDENING.md / hardening/run_verification.sh).
set -uo pipefail
cd /home/user
bash hardening/run_verification.sh
