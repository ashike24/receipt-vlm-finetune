# One command per pipeline stage. Usage: .\run.ps1 <stage>
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet('setup', 'gpu', 'data', 'train200', 'train800', 'predict', 'evaluate', 'demo')]
    [string]$Stage
)
$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
Set-Location $PSScriptRoot

function Invoke-Step {
    & $py @args
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

switch ($Stage) {
    'setup' {
        if (-not (Test-Path $py)) { py -3.12 -m venv .venv }
        Invoke-Step -m pip install --upgrade pip
        Invoke-Step -m pip install -r requirements.txt
    }
    'gpu'      { Invoke-Step -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))" }
    'data'     { Invoke-Step -m src.data }
    'train200' { Invoke-Step -m src.train --n 200 }
    'train800' { Invoke-Step -m src.train --n 800 }
    'predict' {
        foreach ($s in 'zero-shot', 'ocr-llm', 'ft-200', 'ft-800') { Invoke-Step -m src.predict --system $s }
    }
    'evaluate' { Invoke-Step -m src.evaluate }
    'demo'     { Invoke-Step app.py }
}
