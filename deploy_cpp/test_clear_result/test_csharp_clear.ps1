# Verify the C# wrapper layer (EVDll_Segformer.dll) null-result behavior.
# Cannot compile C# on this machine (csc/dotnet blocked by policy), so we load the
# already-built assembly via reflection and call its public/internal members directly.

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8

$bin  = 'D:\qhchen\NewModel\ADevFolder\deploy_cpp\EVDll_Segformer\SegTest\bin'
$eng  = 'C:\Users\hymson\Desktop\SegformerTest\segformer_zhengmian_more_b1_640.engine'
$imgs = Get-ChildItem 'C:\Users\hymson\Desktop\test\*.jpg' | Sort-Object Name

$env:PATH = $bin + ';' +
            'E:\Tensorrt\TensorRT-8.6.1.6\lib;' +
            'E:\opencv_exe\opencv\build\x64\vc16\bin;' +
            'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin;' + $env:PATH
Add-Type -AssemblyName System.Drawing

function Show-Result($id, $name, $expect, $actual, $ok) {
    $flag = if ($ok) { 'PASS' } else { 'FAIL' }
    Write-Host "[$flag] $id $name"
    Write-Host "       expect: $expect"
    Write-Host "       actual: $actual"
}

function Get-BmpHash($bmp) {
    $rect = New-Object System.Drawing.Rectangle(0, 0, $bmp.Width, $bmp.Height)
    $bd = $bmp.LockBits($rect, [System.Drawing.Imaging.ImageLockMode]::ReadOnly, $bmp.PixelFormat)
    try {
        $len = [Math]::Abs($bd.Stride) * $bd.Height
        $buf = [byte[]]::new($len)
        [System.Runtime.InteropServices.Marshal]::Copy($bd.Scan0, $buf, 0, $len)
    } finally {
        $bmp.UnlockBits($bd)
    }
    $sha = [System.Security.Cryptography.SHA1]::Create()
    return [BitConverter]::ToString($sha.ComputeHash($buf)).Replace('-', '').Substring(0, 16)
}

$asm    = [Reflection.Assembly]::LoadFrom("$bin\EVDll_Segformer.dll")
$tModel = $asm.GetType('EVDll_Segformer.SegModel')
$tNative = $asm.GetType('EVDll_Segformer.Native')
Write-Host "=============================================================================="
Write-Host "C# wrapper layer verification: EVDll_Segformer.dll"
Write-Host "assembly : $bin\EVDll_Segformer.dll"
Write-Host "engine   : $eng"
Write-Host "=============================================================================="

$statSize = $tModel.GetMethod('NativeStatSize').Invoke($null, @())
Write-Host "NativeStatSize = $statSize (expect 1800)"

$model = [Activator]::CreateInstance($tModel)
$tModel.GetMethod('Init').Invoke($model, [object[]]@($eng)) | Out-Null
$nc = $tModel.GetMethod('NumClasses').Invoke($model, @())
Write-Host "engine loaded, numClasses = $nc`n"

# ---- C1: Init 后从未推理，GetMask 应返回 null（修复前会抛异常） ----
$c1err = $null
$c1 = $null
try { $c1 = $tModel.GetMethod('GetMask').Invoke($model, @()) }
catch { $c1err = $_.Exception.InnerException.Message }
Show-Result 'C1' 'GetMask right after Init (never inferred)' `
    'returns null, no exception' `
    ("null=" + ($null -eq $c1) + "; exception=" + $(if ($c1err) { $c1err } else { 'none' })) `
    (($null -eq $c1) -and (-not $c1err))

# ---- C2: 成功帧 ----
$bmp1 = [System.Drawing.Bitmap]::new($imgs[0].FullName)
$bmp2 = [System.Drawing.Bitmap]::new($imgs[1].FullName)
$ov1 = $tModel.GetMethod('Run').Invoke($model, [object[]]@($bmp1))
$c2mask = $tModel.GetMethod('GetMask').Invoke($model, @())
$c2ok = (($null -ne $ov1) -and ($null -ne $c2mask) -and
         $c2mask.Width -eq $bmp1.Width -and $c2mask.Height -eq $bmp1.Height)
Show-Result 'C2' 'Run(img1) success frame' `
    'overlay non-null; GetMask non-null with image size' `
    ("overlay=" + $(if ($ov1) { "$($ov1.Width)x$($ov1.Height)" } else { 'null' }) +
     "; mask=" + $(if ($c2mask) { "$($c2mask.Width)x$($c2mask.Height)" } else { 'null' })) `
    $c2ok
$hash1 = if ($c2mask) { Get-BmpHash $c2mask } else { '' }

# ---- C3: 通过反射拿到内部 handle，向 native 注入坏参数（rc=3），GetMask 必须变 null ----
$fi = $tModel.GetField('_handle', [Reflection.BindingFlags]'NonPublic,Instance')
$h = $fi.GetValue($model)
$miFwd = $tNative.GetMethod('SegForward', [Reflection.BindingFlags]'Public,Static')
$rc = $miFwd.Invoke($null, [object[]]@([IntPtr]::Zero, 0, 0, 0, $h))
$c3mask = $tModel.GetMethod('GetMask').Invoke($model, @())
$st = $tModel.GetMethod('GetStat').Invoke($model, @())
$c3ok = (($rc -eq 3) -and ($null -eq $c3mask) -and ($st.ng -eq 0) -and ($st.nbox -eq 0))
Show-Result 'C3' 'inject bad args on the C# handle (rc=3), then GetMask' `
    'rc=3; GetMask=null (no exception); GetStat ng=0 nbox=0' `
    ("rc=$rc; mask=" + $(if ($null -eq $c3mask) { 'null' } else { 'non-null (BUG)' }) +
     "; ng=$($st.ng); nbox=$($st.nbox)") `
    $c3ok

# ---- C4: 失败后恢复 ----
$ov4 = $tModel.GetMethod('Run').Invoke($model, [object[]]@($bmp2))
$c4mask = $tModel.GetMethod('GetMask').Invoke($model, @())
$hash4 = if ($c4mask) { Get-BmpHash $c4mask } else { '' }
$c4ok = (($null -ne $ov4) -and ($null -ne $c4mask) -and ($c4mask.Width -eq $bmp2.Width) -and
         ($hash4 -ne $hash1))
Show-Result 'C4' 'Run(img2) after failure (recovery)' `
    'overlay non-null; mask non-null with img2 size; content differs from C2' `
    ("overlay=" + $(if ($ov4) { "$($ov4.Width)x$($ov4.Height)" } else { 'null' }) +
     "; mask=" + $(if ($c4mask) { "$($c4mask.Width)x$($c4mask.Height)" } else { 'null' }) +
     "; hash1=$hash1; hash4=$hash4") `
    $c4ok

# ---- C5: RunMask 成功后 Run 的 overlay 复用旧 lastInput（记录现状） ----
$okRunMask = $tModel.GetMethod('RunMask').Invoke($model, [object[]]@($bmp1))
$c5mask = $tModel.GetMethod('GetMask').Invoke($model, @())
$c5ok = (($okRunMask -eq $true) -and ($null -ne $c5mask))
Show-Result 'C5' 'RunMask(img1) then GetMask' `
    'RunMask=true; GetMask non-null' `
    ("RunMask=$okRunMask; mask=" + $(if ($c5mask) { "$($c5mask.Width)x$($c5mask.Height)" } else { 'null' })) `
    $c5ok

# ---- C6: 静态槽 AI_Seg1.GetMask 在未 Init 时返回 null ----
$tAI = $asm.GetType('EVDll_Segformer.AI_Seg1')
$c6 = $tAI.GetMethod('GetMask').Invoke($null, @())
Show-Result 'C6' 'AI_Seg1.GetMask before any Init' `
    'returns null' `
    ("null=" + ($null -eq $c6)) `
    ($null -eq $c6)

$tModel.GetMethod('Dispose').Invoke($model, @()) | Out-Null
$bmp1.Dispose(); $bmp2.Dispose()
if ($ov1) { $ov1.Dispose() }
if ($ov4) { $ov4.Dispose() }
Write-Host "`n=============================================================================="
Write-Host "done"
Write-Host "=============================================================================="
