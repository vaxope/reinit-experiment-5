<#
audit.ps1: run the DeepSeek auditor on this repository (read-only) and save its report.

Input:  scripts/audit/audit_prompt.md (or -Prompt), the DeepSeek API key from
        $HOME\.deepseek\api_key (outside the repo, so it can never be committed).
Output: audit_reports\audit_<time>_<model>.md (gitignored).
Where:  local machine only. The auditor is a second Claude Code process whose model calls go
        to DeepSeek's Anthropic-compatible endpoint. It gets only Read/Grep/Glob, no MCP
        servers, no user settings or plugins, and auditor_settings.json blocks data/, runs/,
        *.jsonl and private files, so GPQA text and credentials never reach DeepSeek.
        Claude (the main agent) then verifies each finding before any fix.

Usage:  powershell -File scripts\audit\audit.ps1 [-Model deepseek-v4-pro] [-Prompt path] [-Sections 1,2]
        -Sections keeps only those "### N." priority sections (rules and output format stay), so
        hard sections go to deepseek-v4-pro and simpler ones to deepseek-flash, in parallel.
#>
param(
    [string]$Model = "deepseek-v4-pro",   # strongest model the key lists; "deepseek-flash" is cheaper
    [string]$Prompt = "$PSScriptRoot\audit_prompt.md",
    [string]$Sections = ""                # e.g. "1,2" (a string: -File would read 1,2 as 12); empty = the whole brief
)
$ErrorActionPreference = "Stop"

$text = Get-Content $Prompt -Raw
$secs = @($Sections -split "," | Where-Object { $_ } | ForEach-Object { [int]$_ })
if ($secs) {
    $head, $rest = [regex]::Split($text, '(?m)^## Priority investigations\s*$', 2)
    $body, $tail = [regex]::Split($rest, '(?m)^(?=## Required output)', 2)
    $kept = [regex]::Split($body, '(?m)^(?=### )') |
        Where-Object { $_ -match '^### (\d+)\.' -and $secs -contains [int]$Matches[1] }
    if ($kept.Count -ne $secs.Count) { throw "Sections $($secs -join ',') not all found in $Prompt" }
    $text = $head + "## Priority investigations`n`nThis is a focused pass: audit ONLY the sections " +
        "below, in depth; read other files only as these sections need them.`n`n" + ($kept -join "") + $tail
}

$keyFile = Join-Path $HOME ".deepseek\api_key"
if (-not (Test-Path $keyFile)) { throw "No DeepSeek key at $keyFile (one line, the sk-... key)." }
$repo = (Resolve-Path "$PSScriptRoot\..\..").Path
$reports = Join-Path $repo "audit_reports"
New-Item -ItemType Directory -Force $reports | Out-Null
$tag = if ($secs) { "_s" + ($secs -join "") } else { "" }
$out = Join-Path $reports ("audit_{0}_{1}{2}.md" -f (Get-Date -Format "yyyyMMdd_HHmmss"), $Model, $tag)

# Env vars live only for this script: restored in finally, so a later `claude` in the same
# terminal still uses the normal Anthropic login, and the key is never written anywhere else.
$vars = @{
    ANTHROPIC_BASE_URL                       = "https://api.deepseek.com/anthropic"
    ANTHROPIC_API_KEY                        = (Get-Content $keyFile -Raw).Trim()
    ANTHROPIC_SMALL_FAST_MODEL               = "deepseek-flash"  # background calls go to DeepSeek too
    CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = "1"
    CLAUDE_CODE_DISABLE_AUTO_MEMORY          = "1"               # keep local memory out of the auditor
}
$saved = @{}
foreach ($n in $vars.Keys) { $saved[$n] = [Environment]::GetEnvironmentVariable($n, "Process") }
Push-Location $repo
try {
    foreach ($n in $vars.Keys) { [Environment]::SetEnvironmentVariable($n, $vars[$n], "Process") }
    Write-Host "Auditing with $Model -> $out"
    # Not --bare: bare mode drops Grep/Glob. --setting-sources project skips user settings and
    # plugins; --strict-mcp-config with no config loads no MCP servers; dontAsk denies anything
    # not allowed instead of prompting.
    claude -p $text `
        --model $Model `
        --tools "Read,Grep,Glob" `
        --strict-mcp-config `
        --setting-sources project `
        --settings "$PSScriptRoot\auditor_settings.json" `
        --permission-mode dontAsk |
        Out-File -Encoding utf8 $out
    if ($LASTEXITCODE -ne 0) { throw "claude exited with $LASTEXITCODE; partial report in $out" }
    Write-Host "Done: $out"
} finally {
    Pop-Location
    foreach ($n in $saved.Keys) { [Environment]::SetEnvironmentVariable($n, $saved[$n], "Process") }
}
