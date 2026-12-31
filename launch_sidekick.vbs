Set WshShell = CreateObject("WScript.Shell")
Set FSO = CreateObject("Scripting.FileSystemObject")
ScriptDir = FSO.GetParentFolderName(WScript.ScriptFullName)
PythonW = ScriptDir & "\.venv\Scripts\pythonw.exe"
AppPy = ScriptDir & "\app.py"

If FSO.FileExists(PythonW) Then
    WshShell.CurrentDirectory = ScriptDir
    WshShell.Run """" & PythonW & """ """ & AppPy & """", 0, False
Else
    MsgBox "Sidekick virtual environment not found at: " & PythonW, vbExclamation, "Sidekick"
End If
