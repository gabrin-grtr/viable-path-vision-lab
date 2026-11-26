# Doxygen Code Documentation Guide

This directory contains the configuration to generate interactive, browsable HTML API documentation directly from the Python docstrings, types, and class hierarchies in `src/`.

---

## 1. Prerequisites

To build the Doxygen documentation, ensure `doxygen` is installed on your development host:

### Ubuntu / Debian:
```bash
sudo apt update && sudo apt install -y doxygen graphviz
```

### Fedora / RHEL:
```bash
sudo dnf install -y doxygen graphviz
```

### macOS (Homebrew):
```bash
brew install doxygen graphviz
```

---

## 2. Generating the Documentation

From the project root directory, run:

```bash
doxygen docs/doxygen/Doxyfile
```

This will parse the `src/` directory and generate a complete HTML site in `docs/doxygen/html/`.

---

## 3. Browsing the Generated Documentation

Once generated, open the entry point in any web browser:

```bash
# Direct file opening:
xdg-open docs/doxygen/html/index.html

# Or via a local Python web server:
python3 -m http.server 8090 --directory docs/doxygen/html
```
Then visit `http://localhost:8090`.

---

## 4. Documentation Architecture Responsibilities

| Documentation Domain | Tool / Format | Primary Responsibility |
|:---|:---:|:---|
| **System Architecture & Philosophy** | Markdown (`docs/architecture/`) | Biological sufficiency, conceptual models, zero-copy patterns, CPU pinning, lifecycle. |
| **Data Contracts & Wire Formats** | Markdown (`docs/api/`) | 22-byte binary telemetry contract, ESP32-S3 referential guide, physical unit mappings. |
| **Tool Manuals & Playbooks** | Markdown (`docs/manuals/`) | Step-by-step user guides, GUI screenshot templates, CLI flags, troubleshooting. |
| **Hardware & Environment Notes** | Markdown (`docs/hardware/`) | V4L2 topology, device nodes, Linux kernel driver workarounds. |
| **Code-Level API & Class Hierarchies** | Doxygen (`docs/doxygen/`) | Automated class inheritance, method signatures, parameter types, internal cross-references. |

