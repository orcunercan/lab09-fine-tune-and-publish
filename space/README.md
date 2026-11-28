---
title: Lakeshore Ticket Sorter
emoji: 🚲
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
pinned: false
---

# Lakeshore ticket sorter

Suggests a support queue (billing, bike_fault, station, account) for a bike share
message. The model is
[ORCUNERCAN/lakeshore-ticket-sorter](https://huggingface.co/ORCUNERCAN/lakeshore-ticket-sorter),
fine-tuned on invented messages for AIGC 5005 Lab 09.