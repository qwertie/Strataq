//! Strataq's desktop window. It shows the same page as a browser would: if a Strataq server already answers on
//! port 8080 the window shows it, otherwise the shell starts one (get_server_command) and stops it when the window
//! closes. When another program holds port 8080, the next port that is free or Strataq's is used.
//! The window's own arguments go to the server it starts (`--checkout DIR`, for example).
//!
//! With `--web`, it shows no window: it runs the server for the browser instead (run_for_browser), which an AppImage
//! needs, being one program.

// No console window on Windows
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::ffi::OsString;
use std::fs::File;
use std::io::{BufRead, BufReader, IsTerminal, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;

use tauri::{Manager, RunEvent, WebviewUrl, WebviewWindowBuilder};

/// Usual port of the Strataq server, the one apps are told to use; the first one the shell tries.
const PORT: u16 = 8080;

/// The server this window started, which it stops on exit.
struct Server(Mutex<Option<Child>>);

/// Set in the environment of this program when it starts itself again in a new terminal window (Linux).
const IN_NEW_TERMINAL: &str = "STRATAQ_IN_NEW_TERMINAL";

/// Terminal programs tried on Linux, in order, each with the option after which it takes the command to run; the
/// server's build windows try the same ones (app/src/server/build-window.ts).
#[cfg(not(windows))]
const LINUX_TERMINALS: [(&str, &str); 5] = [
    ("x-terminal-emulator", "-e"),
    ("gnome-terminal", "--"),
    ("konsole", "-e"),
    ("xfce4-terminal", "-x"),
    ("xterm", "-e"),
];

/// The message when find_app_dir finds no app folder.
const NO_APP_DIR: &str = "The Strataq app folder (with src/server/main.ts) was not found. Keep this program in the \
    Strataq folder, or set STRATAQ_APP_DIR.";

fn main() {
    let context = tauri::generate_context!();
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    if args.iter().any(|a| a == "--web") {
        let resources = tauri::utils::platform::resource_dir(context.package_info(), &tauri::Env::default()).ok();
        std::process::exit(run_for_browser(resources, args.into_iter().filter(|a| a != "--web").collect()));
    }
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(Server(Mutex::new(None)))
        .setup(|app| {
            let window = WebviewWindowBuilder::new(app, "main", WebviewUrl::App("index.html".into()))
                .title("Strataq")
                .inner_size(1280.0, 860.0)
                // Let the page receive dropped files (e.g. pictures dropped on the chat composer)
                .disable_drag_drop_handler()
                .build()?;
            let handle = app.handle().clone();
            // Starting the server takes a moment; the window shows "Starting Strataq…" meanwhile
            std::thread::spawn(move || match find_or_start_server(&handle) {
                Ok(url) => {
                    let _ = window.navigate(url.parse().expect("the server prints a valid URL"));
                }
                Err(message) => {
                    let _ = window.eval(&format!(
                        "document.getElementById('message').textContent = {:?}",
                        format!("Strataq could not start.\n\n{message}")
                    ));
                }
            });
            Ok(())
        })
        .build(context)
        .expect("the window could not be created");
    app.run(|handle, event| {
        if let RunEvent::Exit = event {
            // The engine notices that the server's pipe closed and shuts down by itself
            if let Some(mut child) = handle.state::<Server>().0.lock().unwrap().take() {
                let _ = child.kill();
            }
        }
    });
}

/// Gets the address of a Strataq server: the one already running, or one this shell starts. Ports from `PORT` up are
/// tried, skipping those held by other programs. (Two windows opened at the same moment can pick the same free port;
/// the second one's server then fails to start, and the window says so.)
fn find_or_start_server(handle: &tauri::AppHandle) -> Result<String, String> {
    let port = (PORT..=u16::MAX)
        .find(|&port| TcpListener::bind((Ipv4Addr::LOCALHOST, port)).is_ok() || is_strataq_running(port))
        .ok_or("Every port from 8080 up is in use.")?;
    if is_strataq_running(port) {
        return Ok(format!("http://127.0.0.1:{port}"));
    }
    let app_dir = find_app_dir(handle.path().resource_dir().ok()).ok_or(NO_APP_DIR)?;
    let log_path = std::env::temp_dir().join("strataq-server.log");
    let log = File::create(&log_path).map_err(|e| e.to_string())?;
    let mut command = get_server_command(&app_dir);
    command
        .args(["--port", &port.to_string()])
        .args(std::env::args_os().skip(1))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(log);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = command.spawn().map_err(describe_node_failure)?;
    let stdout = child.stdout.take().expect("stdout is piped");
    handle.state::<Server>().0.lock().unwrap().replace(child);

    // The server prints "Strataq is at <url>" once it listens; the rest of its output goes to the log
    let mut lines = BufReader::new(stdout).lines();
    for line in lines.by_ref() {
        let line = line.map_err(|e| e.to_string())?;
        if let Some(found) = line.strip_prefix("Strataq is at ") {
            let found = found.trim().to_string();
            std::thread::spawn(move || lines.for_each(drop));
            return Ok(found);
        }
    }
    let mut details = String::new();
    let _ = File::open(&log_path).and_then(|mut f| f.read_to_string(&mut details));
    Err(format!("The server stopped while starting. Its messages ({}):\n{details}", log_path.display()))
}

/// Runs the server for the browser (`--web`), as the "Strataq in browser" launchers of the other installers do: it
/// opens the page in the default browser and lets other computers on the network use Strataq (`--auto-expose`).
/// `args` go to the server. Started without a terminal (from the app menu), the program shows one, so that the reader
/// sees the page's address and can stop Strataq by closing it: on Linux it starts itself again in a terminal window,
/// on Windows it opens a console. Returns the exit code.
fn run_for_browser(resources: Option<PathBuf>, args: Vec<OsString>) -> i32 {
    let started_in_terminal = std::io::stdout().is_terminal();
    #[cfg(not(windows))]
    if !started_in_terminal && std::env::var_os(IN_NEW_TERMINAL).is_none() && reopen_in_terminal(&args) {
        return 0;
    }
    #[cfg(windows)]
    if !started_in_terminal {
        // SAFETY: AllocConsole takes no arguments; it fails harmlessly if the process has a console
        unsafe { AllocConsole() };
    }
    let code = match find_app_dir(resources) {
        None => {
            eprintln!("{NO_APP_DIR}");
            1
        }
        Some(app_dir) => match get_server_command(&app_dir).args(["--open", "--auto-expose"]).args(args).status() {
            Ok(status) => status.code().unwrap_or(1),
            Err(e) => {
                eprintln!("{}", describe_node_failure(e));
                1
            }
        },
    };
    // A terminal opened for the server closes when this program ends: keep a failure's messages readable
    if code != 0 && (!started_in_terminal || std::env::var_os(IN_NEW_TERMINAL).is_some()) {
        println!("\nPress Enter to close this window.");
        let _ = std::io::stdin().read_line(&mut String::new());
    }
    code
}

/// Starts this program again with `--web` and `args` in a new terminal window. Returns false if no terminal program
/// could be started (or there is no desktop).
#[cfg(not(windows))]
fn reopen_in_terminal(args: &[OsString]) -> bool {
    // An AppImage's program is in a folder that disappears when it ends: start the AppImage itself again
    let Some(exe) = std::env::var_os("APPIMAGE").map(PathBuf::from).or_else(|| std::env::current_exe().ok()) else {
        return false;
    };
    let has_desktop = std::env::var_os("DISPLAY").is_some() || std::env::var_os("WAYLAND_DISPLAY").is_some();
    has_desktop
        && LINUX_TERMINALS.iter().any(|(terminal, option)| {
            Command::new(terminal)
                .arg(option)
                .arg(&exe)
                .arg("--web")
                .args(args)
                .env(IN_NEW_TERMINAL, "1")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .is_ok()
        })
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn AllocConsole() -> i32;
}

/// Gets the command that starts the Strataq server of `app_dir`, without the server's arguments. Node runs the
/// server's TypeScript with the options of TYPESCRIPT_NODE_FLAGS (app/src/base/node-flags.ts).
fn get_server_command(app_dir: &Path) -> Command {
    let mut command = Command::new(find_node(app_dir));
    command.args(["--experimental-transform-types", "--disable-warning=ExperimentalWarning"]);
    command.arg(app_dir.join("src").join("server").join("main.ts")).current_dir(app_dir);
    command
}

/// Explains why Node.js, which runs the server, could not be started.
fn describe_node_failure(error: std::io::Error) -> String {
    format!("Node.js could not be started ({error}). Install Node.js 24 or newer from https://nodejs.org.")
}

/// Returns true if a Strataq server answers on `port`.
fn is_strataq_running(port: u16) -> bool {
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let Ok(mut stream) = TcpStream::connect_timeout(&address, Duration::from_millis(300)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let request = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    let mut answer = String::new();
    stream.write_all(request.as_bytes()).is_ok()
        && stream.read_to_string(&mut answer).is_ok()
        && answer.contains("\"server\":\"strataq\"")
}

/// Finds the folder of the Strataq app (the one holding `src/server/main.ts`): `STRATAQ_APP_DIR`, or the folder
/// this program is in or one above it, or such a folder's `app` subfolder, or the `app` folder among an installed
/// program's resources (`resources`; on Linux they are not beside the program).
fn find_app_dir(resources: Option<PathBuf>) -> Option<PathBuf> {
    let is_app = |dir: &Path| dir.join("src").join("server").join("main.ts").is_file();
    if let Some(dir) = std::env::var_os("STRATAQ_APP_DIR").map(PathBuf::from) {
        return is_app(&dir).then_some(dir);
    }
    let exe = std::env::current_exe().ok()?;
    exe.ancestors()
        .skip(1)
        .flat_map(|dir| [dir.to_path_buf(), dir.join("app")])
        .chain(resources.map(|dir| dir.join("app")))
        .find(|dir| is_app(dir))
}

/// Finds Node.js: a copy beside the app (`app/node/`), or the one on the PATH.
fn find_node(app_dir: &Path) -> PathBuf {
    let name = if cfg!(windows) { "node.exe" } else { "node" };
    let bundled = app_dir.join("node").join(name);
    if bundled.is_file() {
        bundled
    } else {
        PathBuf::from(name)
    }
}
