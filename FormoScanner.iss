[Setup]
AppName=Formo Scanner
AppVersion=1.0
DefaultDirName={autopf}\Formo Scanner
DefaultGroupName=Formo Scanner
OutputDir=D:\New-Features-Formo\installer
OutputBaseFilename=FormoScanner_Setup
SetupIconFile=D:\New-Features-Formo\formo_setup.ico
UninstallDisplayIcon={app}\FORMO_SCANNER.exe
PrivilegesRequired=lowest
Compression=lzma
SolidCompression=yes

[Tasks]
Name: "desktopicon"; Description: "Create a desktop icon"

[Files]
Source: "D:\New-Features-Formo\dist\FORMO_SCANNER\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{group}\Formo Scanner"; Filename: "{app}\FORMO_SCANNER.exe"
Name: "{autodesktop}\Formo Scanner"; Filename: "{app}\FORMO_SCANNER.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\FORMO_SCANNER.exe"; Description: "Open Formo Scanner"; Flags: nowait postinstall skipifsilent