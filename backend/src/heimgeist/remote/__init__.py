"""Training on GPUs of another computer: a cloud provider starts a worker that runs Heimgeist's own trainer.

The desktop app stays in charge. It prepares a *bundle* (the settings, the encoded text, the starting weights),
puts it into the provider's storage, starts a worker on a rented GPU and follows it; the results come back the
same way and become versions here, as after training on this computer.

- ``provider``: what a GPU provider and its storage offer (the generic remote worker interface)
- ``runpod``: RunPod, the first provider
- ``secrets``: keys in the system's keychain
- ``plugins``: the settings of each provider (Plug-ins in the sidebar)
- ``bundle``: what a run needs, written to a folder, and training from such a folder
- ``worker``: the program on the GPU machine (``heimgeist worker``)
- ``session``: the app's side of a remote run: upload, start, follow, stop, download
"""
