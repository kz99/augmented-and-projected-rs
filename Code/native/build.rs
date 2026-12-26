fn main() {
    let name = std::env::var("CARGO_PKG_NAME").unwrap();
    let backend = name.strip_prefix("pcs-").unwrap();
    println!("cargo:rustc-env=CODE_BACKEND={backend}");
    println!("cargo:rustc-check-cfg=cfg(backend,values(\"rs\",\"elliptic\",\"projected\"))");
    println!("cargo:rustc-cfg=backend=\"{backend}\"");
    println!("cargo:rerun-if-changed=../../native");
    println!("cargo:rerun-if-changed=.");
    let pcs = std::env::var_os("CARGO_FEATURE_PCS").is_some();
    let mut native = cc::Build::new();
    if backend == "elliptic" {
        native.files(["plan.cpp", "reference.cpp"]);
    }
    if matches!(backend, "elliptic" | "projected") {
        native.files(["adjoint.cpp", "verifier.cpp"]);
    }
    if pcs {
        native.files(
            ["hash", "multilinear", "ood", "sumcheck"]
                .map(|name| format!("../../native/{name}.cpp")),
        );
    } else {
        native.define("ENCODING_ONLY", None);
    }
    native
        .cpp(true)
        .std("c++20")
        .flag("-mcpu=native")
        .opt_level(3)
        .include(".")
        .include("../../native")
        .include("../../native/include")
        .define(format!("PCS_{}", backend.to_uppercase()).as_str(), None)
        .file("encoder.cpp")
        .files(["arithmetic", "workers"].map(|name| format!("../../native/{name}.cpp")))
        .compile("pcs_native");
    if pcs {
        build_blake3();
    }
}
fn build_blake3() {
    println!("cargo:rerun-if-env-changed=BLAKE3_C_SOURCE");
    let source = std::env::var_os("BLAKE3_C_SOURCE")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| "../../vendor/blake3/c".into());
    let files =
        ["blake3.c", "blake3_dispatch.c", "blake3_portable.c"].map(|name| source.join(name));
    for path in files.iter().chain(
        ["blake3.h", "blake3_impl.h", "blake3_neon.c"]
            .map(|name| source.join(name))
            .iter(),
    ) {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    cc::Build::new()
        .include(source)
        .files(files)
        .file("../../native/merkle_blake3.c")
        .flag("-mcpu=native")
        .flag_if_supported("-Wno-unused-function")
        .opt_level(3)
        .compile("pcs_blake3");
}
