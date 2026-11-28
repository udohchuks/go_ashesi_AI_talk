# Source this once per terminal before running the demos:  . .\env.ps1
$env:YZMA_LIB  = "$PSScriptRoot\lib"
$env:PATH      = "$PSScriptRoot\lib;$env:PATH"
$env:LLM_MODEL = "$PSScriptRoot\models\Qwen3-0.6B-Q4_K_M.gguf"
Write-Output "Stage environment ready! Run: .\bin\00_demo_before.exe"
