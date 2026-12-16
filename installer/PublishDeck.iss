#define MyAppName "PublishDeck"
#define MyAppVersion "0.3.0-beta.1"
#define MyAppPublisher "Neil Studio"
#define MyAppURL "https://github.com/youngfilmliuyao-lang/publishdeck"

[Setup]
AppId={{8D6E7A91-4B2C-4F1A-9E3B-1234567890AB}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
DefaultDirName={autopf}\PublishDeck
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
OutputDir=..\dist
OutputBaseFilename=PublishDeck-Setup-{#MyAppVersion}
SetupIconFile=publishdeck.ico
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=lowest

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional shortcuts:"

[Files]
Source: "..\pyproject.toml"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\src\*"; DestDir: "{app}\src"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\config\languages.yaml"; DestDir: "{app}\config"; Flags: ignoreversion
Source: "..\config\settings.example.yaml"; DestDir: "{app}\config"; Flags: ignoreversion
Source: "..\config\glossary.example.json"; DestDir: "{app}\config"; Flags: ignoreversion
Source: "..\config\thumbnail_template.example.yaml"; DestDir: "{app}\config"; Flags: ignoreversion
Source: "..\launcher\*"; DestDir: "{app}\launcher"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\installer\configure_install.ps1"; DestDir: "{app}\installer"; Flags: ignoreversion
Source: "..\installer\publishdeck.ico"; DestDir: "{app}\installer"; Flags: ignoreversion

[Icons]
Name: "{group}\PublishDeck"; Filename: "{app}\launcher\start_publishdeck.bat"; IconFilename: "{app}\installer\publishdeck.ico"
Name: "{group}\Setup AI Models"; Filename: "{app}\launcher\setup_models.bat"; IconFilename: "{app}\installer\publishdeck.ico"
Name: "{autodesktop}\PublishDeck"; Filename: "{app}\launcher\start_publishdeck.bat"; IconFilename: "{app}\installer\publishdeck.ico"; Tasks: desktopicon

[Run]
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\installer\configure_install.ps1"" -InstallDir ""{app}"" -ModelsRoot ""{code:GetModelsRoot}"""; Flags: runhidden waituntilterminated
Filename: "{app}\launcher\setup_models.bat"; Description: "Download & install local AI models (Qwen3-TTS, OmniVoice, BS-RoFormer, MMS_FA) now"; Flags: postinstall nowait skipifsilent unchecked
Filename: "{app}\launcher\start_publishdeck.bat"; Description: "Launch PublishDeck Web Studio"; Flags: postinstall nowait skipifsilent

[Code]
var
  ModelsDirPage: TInputDirWizardPage;

procedure InitializeWizard;
begin
  ModelsDirPage := CreateInputDirPage(
    wpSelectDir,
    'Select AI Models & Voices Storage Location',
    'Where should PublishDeck store local AI models and voice clones?',
    'Select a folder on a drive with at least 25 GB free space (e.g. D:\PublishDeckModels). You can change this later in Settings.',
    False,
    ''
  );
  ModelsDirPage.Add('');
  ModelsDirPage.Values[0] := 'D:\PublishDeckModels';
end;

function GetModelsRoot(Param: String): String;
begin
  Result := ModelsDirPage.Values[0];
end;