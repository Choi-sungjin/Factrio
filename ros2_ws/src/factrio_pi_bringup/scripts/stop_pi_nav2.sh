#!/usr/bin/env bash
pkill -f "factrio_navigation" 2>/dev/null || true
pkill -f "nav2_container" 2>/dev/null || true
pkill -f "scan_range_filter_node" 2>/dev/null || true
pkill -f "cmd_vel_hold_node" 2>/dev/null || true
pkill -f "amcl_settle_node" 2>/dev/null || true
