Push-Location -LiteralPath $PSScriptRoot
try {
    python -m gui
    if ($LASTEXITCODE -ne 0) { throw "GUI exited with code $LASTEXITCODE" }
} finally {
    Pop-Location
}
