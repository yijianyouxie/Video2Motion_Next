-- ============================================================
-- max_export_fbx.ms — load a character .max + a .bip and export FBX
-- for the browser 3D preview (Max 2016 -> Blender -> GLB).
--
-- Params file (repo root) max_export_params.txt, 6 lines:
--   1 bip path
--   2 output fbx path
--   3 max scene relative path (relative to repo root)
--   4 character mesh node name (logged; all geometry is exported)
--   5 fps
--   6 frame count
--
-- Result: max_export_result.txt (OK / ERROR ...)
-- Log:    max_export_log.txt
-- ============================================================

try (
    local hwnd = windows.getMAXHWND()
    if hwnd != undefined do ( windows.sendMessage hwnd 0x0112 0xF020 0 )
) catch ()

netIO = dotNetClass "System.IO.File"
scriptFull = getSourceFileName()
baseDir = substituteString ((pathConfig.removePathLeaf scriptFull) + "/") "\\" "/"
paramsFile = baseDir + "max_export_params.txt"
resultFile = baseDir + "max_export_result.txt"
logFile = baseDir + "max_export_log.txt"

bipPath = ""
outFbx = ""
maxRel = ""
meshName = ""
fpsParam = 30
fcountParam = 0
bipRoot = undefined
meshNode = undefined
toSelect = #()

try ( netIO.Delete resultFile ) catch ()
try ( netIO.Delete logFile ) catch ()
fn logResult msg = ( try ( netIO.AppendAllText logFile (msg + "\n") ) catch () )

logResult ("baseDir=" + baseDir)
logResult ("paramsFile=" + paramsFile)
logResult "before params try"

try (
    logResult "inside params try"
    logResult "before ReadAllLines"
    local lines = netIO.ReadAllLines paramsFile
    logResult ("params lines=" + (lines.count as string))
    if lines.count < 6 do ( throw "max_export_params.txt needs 6 lines" )
    bipPath = trimLeft (lines[1] as string)
    outFbx = trimLeft (lines[2] as string)
    maxRel = trimLeft (lines[3] as string)
    meshName = trimLeft (lines[4] as string)
    fpsParam = (trimLeft (lines[5] as string)) as integer
    fcountParam = (trimLeft (lines[6] as string)) as integer
    logResult ("params: bip=" + bipPath + " fbx=" + outFbx + " max=" + maxRel + " mesh=" + meshName + " fps=" + (fpsParam as string) + " frames=" + (fcountParam as string))
) catch (
    logResult ("ERROR params: " + ((getCurrentException()) as string))
    try ( netIO.WriteAllText resultFile ("ERROR params: " + ((getCurrentException()) as string)) ) catch ()
    quitMAX #noPrompt
)

try (
    units.SystemType = #centimeters
    units.DisplayType = #metric
    units.MetricType = #centimeters

    logResult ("loading " + (baseDir + maxRel))
    loadMaxFile (baseDir + maxRel)
    frameRate = fpsParam
    sleep 0.5

    for o in objects where ((classof o.baseobject) == Biped_Object) do (
        local r = o.controller.rootNode
        if r != undefined and r.name == "Bip01" do ( bipRoot = r )
    )
    if bipRoot == undefined do ( throw "Bip01 not found in scene" )
    logResult ("bipRoot=" + bipRoot.name)

    meshNode = getNodeByName meshName
    if meshNode == undefined do ( logResult ("WARN mesh not found: " + meshName) )

    local bipCtrl = bipRoot.controller
    bipCtrl.figureMode = false
    sleep 0.3
    biped.loadBipFile bipCtrl bipPath
    logResult "bip loaded"

    -- animationRange start/end are FRAME numbers, not ticks. Using
    -- (frame_count-1)*TicksPerFrame here made the range 0..48000 frames;
    -- FBX then baked the whole BIP clip into its first few ticks and the
    -- rest of the clip froze on the last pose. Keep it in frames.
    animationRange = interval 0 (fcountParam - 1)
    logResult ("range 0 .. " + ((fcountParam - 1) as string))

    for o in objects where (superClassOf o == GeometryClass) do append toSelect o
    append toSelect bipRoot
    select toSelect
    logResult ("selected " + (toSelect.count as string) + " objects")

    try ( FbxExporterSetParam "Animation" true ) catch ( logResult ("param Animation: " + ((getCurrentException()) as string)) )
    try ( FbxExporterSetParam "BakeAnimation" true ) catch ( logResult ("param BakeAnimation: " + ((getCurrentException()) as string)) )
    -- BakeFrameStep is the FRAME interval for resampling during bake. With the
    -- corrected frames-based animationRange, 1 => one baked key per frame (301
    -- keys for a 301-frame clip, ~1 MB FBX). Using TicksPerFrame (160) here
    -- baked only every 160th frame and collapsed the animation.
    try ( FbxExporterSetParam "BakeFrameStep" 1 ) catch ( logResult ("param BakeFrameStep: " + ((getCurrentException()) as string)) )
    try ( FbxExporterSetParam "EmbedTextures" true ) catch ( logResult ("param EmbedTextures: " + ((getCurrentException()) as string)) )
    try ( FbxExporterSetParam "Triangulate" true ) catch ( logResult ("param Triangulate: " + ((getCurrentException()) as string)) )
    try ( FbxExporterSetParam "SmoothingGroups" true ) catch ( logResult ("param SmoothingGroups: " + ((getCurrentException()) as string)) )

    try ( netIO.Delete outFbx ) catch ()
    exportFile outFbx #noPrompt selectedOnly:true using:FBXExporter
    if not (netIO.Exists outFbx) do ( throw ("FBX was not created: " + outFbx) )
    logResult ("FBX OK: " + outFbx)
    netIO.WriteAllText resultFile "OK"
) catch (
    local msg = "ERROR: " + ((getCurrentException()) as string)
    logResult msg
    try ( netIO.WriteAllText resultFile msg ) catch ()
)

quitMAX #noPrompt
