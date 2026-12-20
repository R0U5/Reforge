; Reforge 1.2.0
; Per-user install, no elevation, bootstrap first-run environment, upgrade in place.

[Setup]
AppId=7ed28904-4c4a-49d6-b457-405be3fc9446
AppName=Reforge
AppVersion=1.2.0
AppVerName=Reforge 1.2.0
AppPublisher=Reforge
AppPublisherURL=https://github.com/R0U5/Reforge
AppSupportURL=https://github.com/R0U5/Reforge/issues
AppUpdatesURL=https://github.com/R0U5/Reforge/releases
VersionInfoVersion=1.2.0
VersionInfoCompany=Reforge
VersionInfoDescription=Reforge Setup
DefaultDirName={localappdata}\Programs\Reforge
DefaultGroupName=Reforge
DisableProgramGroupPage=yes
DisableDirPage=auto
UsePreviousAppDir=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=Reforge-Setup-1.2.0
SetupIconFile=assets\app.ico
WizardStyle=modern
WizardImageFile=assets\wizard.bmp
WizardSmallImageFile=assets\wizard_small.bmp
Compression=lzma2/max
SolidCompression=yes
MinVersion=10.0
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=yes
RestartApplications=no
SetupLogging=yes
UninstallDisplayIcon={app}\packaging\bootstrap.cmd
UninstallDisplayName=Reforge
ChangesAssociations=no
; Signing is off by default. Configure a sign tool in Inno, then uncomment:
;SignTool=signtool
;SignedUninstaller=yes

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\dist\payload\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs restartreplace

[Icons]
Name: "{group}\Reforge"; Filename: "{app}\packaging\bootstrap.cmd"; WorkingDir: "{app}"; Comment: "Launch Reforge"
Name: "{autodesktop}\Reforge"; Filename: "{app}\packaging\bootstrap.cmd"; WorkingDir: "{app}"; Tasks: desktopicon; Comment: "Launch Reforge"

[Run]
Filename: "{app}\packaging\bootstrap.cmd"; Description: "{cm:LaunchProgram,Reforge}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}"

[Code]
procedure WriteVersionInfoFile;
var
  VersionInfo: String;
  VersionInfoFile: String;
  Timestamp: String;
begin
  Timestamp := GetDateTimeString('yyyy-mm-dd hh:nn:ss', '-', ':');
  VersionInfo := '{' + #13#10 +
                 '  "app": "reforge",' + #13#10 +
                 '  "version": "1.2.0",' + #13#10 +
                 '  "installed": "' + Timestamp + '",' + #13#10 +
                 '  "appid": "7ed28904-4c4a-49d6-b457-405be3fc9446",' + #13#10 +
                 '  "needsNetwork": true,' + #13#10 +
                 '  "needsGpu": true' + #13#10 +
                 '}';
  VersionInfoFile := ExpandConstant('{app}\version.json');
  ForceDirectories(ExpandConstant('{app}'));
  SaveStringToFile(VersionInfoFile, VersionInfo, False);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
  begin
    WriteVersionInfoFile;
  end;
end;