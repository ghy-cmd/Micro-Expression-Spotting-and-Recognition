#!/usr/bin/env bash
set -euo pipefail

# 使用 aria2c 多连接下载 SAMM Long Videos 分卷到 data/
# - 只用 aria2c（不使用 wget/curl）
# - URL 留空，你自己粘贴/填入
# - 需要 Cookie（callback 校验），通过环境变量 QUARK_COOKIE 传入
# - UA/Referer 可按需要覆盖（默认给一个常用值）

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${ROOT_DIR}/data"

mkdir -p "${DATA_DIR}"
cd "${DATA_DIR}"

echo "=================================="
echo "longvideos 分卷下载 -> ${DATA_DIR}"
echo "工具: aria2c (多连接)"
echo "=================================="

if ! command -v aria2c >/dev/null 2>&1; then
  echo "[错误] 未找到 aria2c。请先安装 aria2 (aria2c)" >&2
  exit 1
fi

QUARK_COOKIE="${QUARK_COOKIE:-}"
if [[ -z "${QUARK_COOKIE}" ]]; then
  echo "[错误] 未检测到 QUARK_COOKIE（该直链需要登录态 Cookie）。" >&2
  echo "       先执行：export QUARK_COOKIE='...你的Cookie...'" >&2
  exit 1
fi

# 你可以用环境变量覆盖以下头：
UA="${UA:-Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) quark-cloud-drive/3.20.0 Chrome/112.0.5615.165 Electron/24.1.3.8 Safari/537.36}"
REFERER="${REFERER:-https://pan.quark.cn/}"

# 多连接参数（按需调整/覆盖）
# -x: 单服务器最大连接数
# -s: 分段数
# --min-split-size: 每段最小大小（太小会导致连接数过多）
# -j: 并行下载任务数（这个脚本一次只下一个文件，所以可保持 1）
ARIA_X="${ARIA_X:-16}"
ARIA_S="${ARIA_S:-16}"
ARIA_MIN_SPLIT_SIZE="${ARIA_MIN_SPLIT_SIZE:-10M}"
ARIA_TRIES="${ARIA_TRIES:-5}"

aria2_one() {
  local url="$1"
  local out="$2"

  if [[ -z "${url}" ]]; then
    echo "[跳过] ${out} 的 URL 为空" >&2
    return 0
  fi

  echo ""
  echo "[下载] ${out}"

  aria2c -c \
    -x "${ARIA_X}" -s "${ARIA_S}" -j 1 \
    --min-split-size="${ARIA_MIN_SPLIT_SIZE}" \
    --max-tries="${ARIA_TRIES}" \
    --retry-wait=2 \
    --file-allocation=none \
    --summary-interval=5 \
    --console-log-level=notice \
    --header="User-Agent: ${UA}" \
    --header="Referer: ${REFERER}" \
    --header="Cookie: ${QUARK_COOKIE}" \
    --out "${out}" \
    "${url}"
}

# ==============================
# 把你复制的 aria2c 命令里的 URL 填到下面（保留双引号）
# ==============================
URL1="https://dl-pc-sz-cf.pds.quark.cn/paSedbHx/4103238240/62ba92db1fddfd495b8b4393b241f35f6fb88455/62ba92db710460e4046440368da1c144895e3e45?Expires=1774620998&OSSAccessKeyId=LTAI5tJJpWQEfrcKHnd1LqsZ&Signature=cNp%2B3Nk8N2KggubEYpkTz%2Fon0bo%3D&x-oss-traffic-limit=503316480&response-content-disposition=attachment%3B%20filename%3DSAMM_longvideos.z01%3Bfilename%2A%3Dutf-8%27%27SAMM_longvideos.z01&callback-var=eyJ4OmF1IjoiMTc3NDYyMDk5OC00MTkzMjgwLTE2NzcyMC0zZGU3IiwieDpvcmsiOiJ5Ynh6MzU5UGxvZFA3MzZET2VkNDIyR096ODFQdnJNZ1NFWUhnTXk3QSIsIng6dWQiOiIxNi00LTUtMC02LU4tNC1OLTEtMTYtMi1OLU4tTi1OIiwieDpzcCI6IjEwMCIsIng6dG9rZW4iOiI0LTZjZmNkMzQ1ZjhiYmE0ZTgwMjAwZmYwYTU4ZTExOTI0LTgtMS01MTIwMC0xZTBkZWIzNDIzMTQ0NWIxOTEyOGVhNTIzOWU2OTg4OS0xMDI0MC0wLTAtMC0xNTBlNGE4MzkxNWRhZjA1MDI1ZWNmYjhkODAxOThmYSIsIng6dHRsIjoiMTY3NzIwIn0%3D&abt=8_0_&dfi=169&callback=eyJjYWxsYmFja0JvZHlUeXBlIjoiYXBwbGljYXRpb24vanNvbiIsImNhbGxiYWNrU3RhZ2UiOiJiZWZvcmUtZXhlY3V0ZSIsImNhbGxiYWNrRmFpbHVyZUFjdGlvbiI6Imlnbm9yZSIsImNhbGxiYWNrVXJsIjoiaHR0cHM6Ly9jbG91ZC1hdXRoLmRyaXZlLnF1YXJrLmNuL291dGVyL29zcy9jaGVja3BsYXkiLCJjYWxsYmFja0JvZHkiOiJ7XCJob3N0XCI6JHtodHRwSGVhZGVyLmhvc3R9LFwic2l6ZVwiOiR7c2l6ZX0sXCJyYW5nZVwiOiR7aHR0cEhlYWRlci5yYW5nZX0sXCJyZWZlcmVyXCI6JHtodHRwSGVhZGVyLnJlZmVyZXJ9LFwiY29va2llXCI6JHtodHRwSGVhZGVyLmNvb2tpZX0sXCJtZXRob2RcIjoke2h0dHBIZWFkZXIubWV0aG9kfSxcInVscnBcIjoke2h0dHBIZWFkZXIueC11bHJwfSxcImlwXCI6JHtjbGllbnRJcH0sXCJwb3J0XCI6JHtjbGllbnRQb3J0fSxcIm9ya1wiOiR7eDpvcmt9LFwib2JqZWN0XCI6JHtvYmplY3R9LFwic3BcIjoke3g6c3B9LFwidWRcIjoke3g6dWR9LFwidG9rZW5cIjoke3g6dG9rZW59LFwiYXVcIjoke3g6YXV9LFwidHRsXCI6JHt4OnR0bH0sXCJkdF9zcFwiOiR7eDpkdF9zcH0sXCJoc3BcIjoke3g6aHNwfSxcImNsaWVudF90b2tlblwiOiR7cXVlcnlTdHJpbmcuY2xpZW50X3Rva2VufX0ifQ%3D%3D&ud=16-4-5-0-6-N-4-N-1-16-2-N-N-N-N"
URL2="https://dl-pc-sz-cf.pds.quark.cn/40IlF99I/4103238240/62ba92dbc6cabffc95014d59ae33cef0d6b533a7/62ba92db421b6bfb9aa641068b30484ef2537308?Expires=1774620998&OSSAccessKeyId=LTAI5tJJpWQEfrcKHnd1LqsZ&Signature=FG1ieVUHdZG2rEICJS8OPm%2F7OcA%3D&x-oss-traffic-limit=503316480&response-content-disposition=attachment%3B%20filename%3DSAMM_longvideos.z02%3Bfilename%2A%3Dutf-8%27%27SAMM_longvideos.z02&callback-var=eyJ4OmF1IjoiMTc3NDYyMDk5OC00MTkzMjgwLTE2NzcyMC1jNmQ1IiwieDpvcmsiOiJ5S0dzMTIxbzVNaXYxNjZDNG5BOTMxbzdlRng3ODkwWDN2dW11OWRtMyIsIng6dWQiOiIxNi00LTYtMC02LU4tNC1OLTEtMTYtMi1OLU4tTi1OIiwieDpzcCI6IjEwMCIsIng6dG9rZW4iOiI0LTZjZmNkMzQ1ZjhiYmE0ZTgwMjAwZmYwYTU4ZTExOTI0LTgtMS01MTIwMC1jMTBhZDE4ZjMyOTc0MWRjYWY5YjM2ODk1ZDQ4MDc0Mi0xMDI0MC0wLTAtMC05NDQ1NWRjYTAzYTAxYzZlMmYwODg2ZjZmOWM1ZTVjNCIsIng6dHRsIjoiMTY3NzIwIn0%3D&abt=8_0_&dfi=169&callback=eyJjYWxsYmFja0JvZHlUeXBlIjoiYXBwbGljYXRpb24vanNvbiIsImNhbGxiYWNrU3RhZ2UiOiJiZWZvcmUtZXhlY3V0ZSIsImNhbGxiYWNrRmFpbHVyZUFjdGlvbiI6Imlnbm9yZSIsImNhbGxiYWNrVXJsIjoiaHR0cHM6Ly9jbG91ZC1hdXRoLmRyaXZlLnF1YXJrLmNuL291dGVyL29zcy9jaGVja3BsYXkiLCJjYWxsYmFja0JvZHkiOiJ7XCJob3N0XCI6JHtodHRwSGVhZGVyLmhvc3R9LFwic2l6ZVwiOiR7c2l6ZX0sXCJyYW5nZVwiOiR7aHR0cEhlYWRlci5yYW5nZX0sXCJyZWZlcmVyXCI6JHtodHRwSGVhZGVyLnJlZmVyZXJ9LFwiY29va2llXCI6JHtodHRwSGVhZGVyLmNvb2tpZX0sXCJtZXRob2RcIjoke2h0dHBIZWFkZXIubWV0aG9kfSxcInVscnBcIjoke2h0dHBIZWFkZXIueC11bHJwfSxcImlwXCI6JHtjbGllbnRJcH0sXCJwb3J0XCI6JHtjbGllbnRQb3J0fSxcIm9ya1wiOiR7eDpvcmt9LFwib2JqZWN0XCI6JHtvYmplY3R9LFwic3BcIjoke3g6c3B9LFwidWRcIjoke3g6dWR9LFwidG9rZW5cIjoke3g6dG9rZW59LFwiYXVcIjoke3g6YXV9LFwidHRsXCI6JHt4OnR0bH0sXCJkdF9zcFwiOiR7eDpkdF9zcH0sXCJoc3BcIjoke3g6aHNwfSxcImNsaWVudF90b2tlblwiOiR7cXVlcnlTdHJpbmcuY2xpZW50X3Rva2VufX0ifQ%3D%3D&ud=16-4-6-0-6-N-4-N-1-16-2-N-N-N-N"
URL3="https://dl-pc-sz-cf.pds.quark.cn/FCBFdGpP/4103238240/62ba92db52bd489b0f304c7289a6497efed3460a/62ba92dbf3c14b81f88d463b909105e70bb3a8ea?Expires=1774620998&OSSAccessKeyId=LTAI5tJJpWQEfrcKHnd1LqsZ&Signature=%2Bi%2Fikr1QK%2BrmgLZXH4Nf4wcr6%2B0%3D&x-oss-traffic-limit=503316480&response-content-disposition=attachment%3B%20filename%3DSAMM_longvideos.z03%3Bfilename%2A%3Dutf-8%27%27SAMM_longvideos.z03&callback-var=eyJ4OmF1IjoiMTc3NDYyMDk5OC00MTkzMjgwLTE2NzcyMC1kMmM0IiwieDpvcmsiOiJ4cEI2MTNPN29qdzYzNDJnbGg5MjFhNXcwTjdTZE1wVldpaXI5WXVXciIsIng6dWQiOiIxNi00LTYtMC02LU4tNC1OLTEtMTYtMi1OLU4tTi1OIiwieDpzcCI6IjEwMCIsIng6dG9rZW4iOiI0LTZjZmNkMzQ1ZjhiYmE0ZTgwMjAwZmYwYTU4ZTExOTI0LTgtMS01MTIwMC0zY2ZhNmExNzY0ODM0ZWFhODM4YWFiZTJhM2Y3NTBhYS0xMDI0MC0wLTAtMC0wMWQ1YThhZWJmOTM3ZDhlODE4ODE0NjM0ODAxYzJjNSIsIng6dHRsIjoiMTY3NzIwIn0%3D&abt=8_0_&dfi=169&callback=eyJjYWxsYmFja0JvZHlUeXBlIjoiYXBwbGljYXRpb24vanNvbiIsImNhbGxiYWNrU3RhZ2UiOiJiZWZvcmUtZXhlY3V0ZSIsImNhbGxiYWNrRmFpbHVyZUFjdGlvbiI6Imlnbm9yZSIsImNhbGxiYWNrVXJsIjoiaHR0cHM6Ly9jbG91ZC1hdXRoLmRyaXZlLnF1YXJrLmNuL291dGVyL29zcy9jaGVja3BsYXkiLCJjYWxsYmFja0JvZHkiOiJ7XCJob3N0XCI6JHtodHRwSGVhZGVyLmhvc3R9LFwic2l6ZVwiOiR7c2l6ZX0sXCJyYW5nZVwiOiR7aHR0cEhlYWRlci5yYW5nZX0sXCJyZWZlcmVyXCI6JHtodHRwSGVhZGVyLnJlZmVyZXJ9LFwiY29va2llXCI6JHtodHRwSGVhZGVyLmNvb2tpZX0sXCJtZXRob2RcIjoke2h0dHBIZWFkZXIubWV0aG9kfSxcInVscnBcIjoke2h0dHBIZWFkZXIueC11bHJwfSxcImlwXCI6JHtjbGllbnRJcH0sXCJwb3J0XCI6JHtjbGllbnRQb3J0fSxcIm9ya1wiOiR7eDpvcmt9LFwib2JqZWN0XCI6JHtvYmplY3R9LFwic3BcIjoke3g6c3B9LFwidWRcIjoke3g6dWR9LFwidG9rZW5cIjoke3g6dG9rZW59LFwiYXVcIjoke3g6YXV9LFwidHRsXCI6JHt4OnR0bH0sXCJkdF9zcFwiOiR7eDpkdF9zcH0sXCJoc3BcIjoke3g6aHNwfSxcImNsaWVudF90b2tlblwiOiR7cXVlcnlTdHJpbmcuY2xpZW50X3Rva2VufX0ifQ%3D%3D&ud=16-4-6-0-6-N-4-N-1-16-2-N-N-N-N"
URL4="https://dl-pc-sz-cf.pds.quark.cn/M2NTAYSz/4103238240/62ba92dbad9acc4307ee4e3ea89e3bbba83e3a90/62ba92dbe6794d84817a4431bcad3bf1ba0812f1?Expires=1774620998&OSSAccessKeyId=LTAI5tJJpWQEfrcKHnd1LqsZ&Signature=Ru5%2FWIM5JOgNX4wny6fap0e2rFQ%3D&x-oss-traffic-limit=503316480&response-content-disposition=attachment%3B%20filename%3DSAMM_longvideos.z04%3Bfilename%2A%3Dutf-8%27%27SAMM_longvideos.z04&callback-var=eyJ4OmF1IjoiMTc3NDYyMDk5OC00MTkzMjgwLTE2NzcyMC1lM2FkIiwieDpvcmsiOiJtSTkzOVZxWmhONDc1R3dTTjQyN0JXelE4Z2trTXdIM0N0YXpWcEkyMSIsIng6dWQiOiIxNi00LTYtMC02LU4tNC1OLTEtMTYtMi1OLU4tTi1OIiwieDpzcCI6IjEwMCIsIng6dG9rZW4iOiI0LTZjZmNkMzQ1ZjhiYmE0ZTgwMjAwZmYwYTU4ZTExOTI0LTgtMS01MTIwMC1lMDNkNzA1ZTA1YjA0MzBiYTU4NjJhZDM3MGJlNWY2Ny0xMDI0MC0wLTAtMC00NmE1MjcxOTdmZjQyMzlmNGI1NjRmMDY2NWI4N2RkMCIsIng6dHRsIjoiMTY3NzIwIn0%3D&abt=8_0_&dfi=169&callback=eyJjYWxsYmFja0JvZHlUeXBlIjoiYXBwbGljYXRpb24vanNvbiIsImNhbGxiYWNrU3RhZ2UiOiJiZWZvcmUtZXhlY3V0ZSIsImNhbGxiYWNrRmFpbHVyZUFjdGlvbiI6Imlnbm9yZSIsImNhbGxiYWNrVXJsIjoiaHR0cHM6Ly9jbG91ZC1hdXRoLmRyaXZlLnF1YXJrLmNuL291dGVyL29zcy9jaGVja3BsYXkiLCJjYWxsYmFja0JvZHkiOiJ7XCJob3N0XCI6JHtodHRwSGVhZGVyLmhvc3R9LFwic2l6ZVwiOiR7c2l6ZX0sXCJyYW5nZVwiOiR7aHR0cEhlYWRlci5yYW5nZX0sXCJyZWZlcmVyXCI6JHtodHRwSGVhZGVyLnJlZmVyZXJ9LFwiY29va2llXCI6JHtodHRwSGVhZGVyLmNvb2tpZX0sXCJtZXRob2RcIjoke2h0dHBIZWFkZXIubWV0aG9kfSxcInVscnBcIjoke2h0dHBIZWFkZXIueC11bHJwfSxcImlwXCI6JHtjbGllbnRJcH0sXCJwb3J0XCI6JHtjbGllbnRQb3J0fSxcIm9ya1wiOiR7eDpvcmt9LFwib2JqZWN0XCI6JHtvYmplY3R9LFwic3BcIjoke3g6c3B9LFwidWRcIjoke3g6dWR9LFwidG9rZW5cIjoke3g6dG9rZW59LFwiYXVcIjoke3g6YXV9LFwidHRsXCI6JHt4OnR0bH0sXCJkdF9zcFwiOiR7eDpkdF9zcH0sXCJoc3BcIjoke3g6aHNwfSxcImNsaWVudF90b2tlblwiOiR7cXVlcnlTdHJpbmcuY2xpZW50X3Rva2VufX0ifQ%3D%3D&ud=16-4-6-0-6-N-4-N-1-16-2-N-N-N-N"
URL5="https://dl-pc-sz-cf.pds.quark.cn/LbDFAW2W/4103238240/62ba92dbbcb2dff4c5af49df82d901a9431e9d91/62ba92db0ecc923873574638a8933f455b6a815c?Expires=1774482098&OSSAccessKeyId=LTAI5tJJpWQEfrcKHnd1LqsZ&Signature=dUrqEGgpGAbBmqgJaoCiHoWcgIM%3D&x-oss-traffic-limit=503316480&response-content-disposition=attachment%3B%20filename%3DSAMM_longvideos.zip%3Bfilename%2A%3Dutf-8%27%27SAMM_longvideos.zip&callback-var=eyJ4OmF1IjoiMTc3NDQ4MjA5OC03MjA4NDAtMjg4MjAtOWE5YyIsIng6b3JrIjoiblFrMjEyQndaZ3MxMTdyZ0dsMTM1YmZaMDR5V3dzV25Cdkkwd2ZJcjEiLCJ4OnVkIjoiMTYtNC01LTAtNy1OLTQtTi0xLTE2LTItTi1OLU4tTiIsIng6c3AiOiIxMDAiLCJ4OnRva2VuIjoiNC02Y2ZjZDM0NWY4YmJhNGU4MDIwMGZmMGE1OGUxMTkyNC04LTEtNTEyMDAtNDFmMGQ4M2Y0YjljNGU0MTk3NTdmZDRjYWY1OTgxY2EtMTAyNDAtMC0wLTAtZTdjOTY3YjA3MTFmY2MzOTY2NzY1MWNkYTE4ZDJkZGUiLCJ4OnR0bCI6IjI4ODIwIn0%3D&abt=8_0_&dfi=169&callback=eyJjYWxsYmFja0JvZHlUeXBlIjoiYXBwbGljYXRpb24vanNvbiIsImNhbGxiYWNrU3RhZ2UiOiJiZWZvcmUtZXhlY3V0ZSIsImNhbGxiYWNrRmFpbHVyZUFjdGlvbiI6Imlnbm9yZSIsImNhbGxiYWNrVXJsIjoiaHR0cHM6Ly9jbG91ZC1hdXRoLmRyaXZlLnF1YXJrLmNuL291dGVyL29zcy9jaGVja3BsYXkiLCJjYWxsYmFja0JvZHkiOiJ7XCJob3N0XCI6JHtodHRwSGVhZGVyLmhvc3R9LFwic2l6ZVwiOiR7c2l6ZX0sXCJyYW5nZVwiOiR7aHR0cEhlYWRlci5yYW5nZX0sXCJyZWZlcmVyXCI6JHtodHRwSGVhZGVyLnJlZmVyZXJ9LFwiY29va2llXCI6JHtodHRwSGVhZGVyLmNvb2tpZX0sXCJtZXRob2RcIjoke2h0dHBIZWFkZXIubWV0aG9kfSxcInVscnBcIjoke2h0dHBIZWFkZXIueC11bHJwfSxcImlwXCI6JHtjbGllbnRJcH0sXCJwb3J0XCI6JHtjbGllbnRQb3J0fSxcIm9ya1wiOiR7eDpvcmt9LFwib2JqZWN0XCI6JHtvYmplY3R9LFwic3BcIjoke3g6c3B9LFwidWRcIjoke3g6dWR9LFwidG9rZW5cIjoke3g6dG9rZW59LFwiYXVcIjoke3g6YXV9LFwidHRsXCI6JHt4OnR0bH0sXCJkdF9zcFwiOiR7eDpkdF9zcH0sXCJoc3BcIjoke3g6aHNwfSxcImNsaWVudF90b2tlblwiOiR7cXVlcnlTdHJpbmcuY2xpZW50X3Rva2VufX0ifQ%3D%3D&ud=16-4-5-0-7-N-4-N-1-16-2-N-N-N-N"

aria2_one "${URL1}" "SAMM_longvideos.z01"
aria2_one "${URL2}" "SAMM_longvideos.z02"
aria2_one "${URL3}" "SAMM_longvideos.z03"
aria2_one "${URL4}" "SAMM_longvideos.z04"
aria2_one "${URL5}" "SAMM_longvideos.zip"


echo ""
echo "完成。当前目录文件："
ls -lh "${DATA_DIR}" | sed -n '1,200p'
