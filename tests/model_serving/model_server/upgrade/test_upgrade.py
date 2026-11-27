import pytest
import structlog
from kubernetes.dynamic import DynamicClient
from ocp_resources.inference_service import InferenceService

from tests.model_serving.model_server.upgrade.utils import (
    capture_isvc_baseline,
    load_baseline_from_configmap,
    save_baseline_to_configmap,
    verify_inference_generation,
    verify_isvc_pods_not_restarted_against_baseline,
    verify_model_status_loaded,
    verify_serving_runtime_generation,
)
from tests.model_serving.model_server.utils import skip_test, verify_inference_response
from utilities.constants import Protocols
from utilities.inference_utils import Inference
from utilities.manifests.onnx import ONNX_INFERENCE_CONFIG
from utilities.manifests.openvino import OPENVINO_KSERVE_INFERENCE_CONFIG

pytestmark = [pytest.mark.rawdeployment, pytest.mark.usefixtures("valid_aws_config")]

LOGGER = structlog.get_logger(name=__name__)


class TestPreUpgradeModelServer:
    """Validate raw deployment model inference before an operator upgrade.

    Steps:
        1. Deploy an OVMS inference service as a raw deployment.
        2. Send an inference request via the internal HTTP route and verify a successful response.
        3. Capture baseline values (generation, restart counts) to ConfigMap.
    """

    @pytest.mark.pre_upgrade
    @pytest.mark.dependency(name="raw_deployment_exists")
    def test_raw_deployment_pre_upgrade_exists(self, inference_service_fixture: InferenceService):
        """Verify raw deployment InferenceService exists before upgrade"""
        assert inference_service_fixture.exists, f"InferenceService {inference_service_fixture.name} does not exist"

    @pytest.mark.pre_upgrade
    @pytest.mark.dependency(depends=["raw_deployment_exists"])
    def test_save_baseline(self, admin_client: DynamicClient, inference_service_fixture: InferenceService):
        baseline = capture_isvc_baseline(client=admin_client, isvc=inference_service_fixture)
        cm = save_baseline_to_configmap(
            client=admin_client,
            namespace=inference_service_fixture.namespace,
            baselines={inference_service_fixture.name: baseline},
        )
        assert cm.exists, f"Baseline ConfigMap '{cm.name}' not created in namespace '{cm.namespace}'"
        LOGGER.info(event=f"[PRE-UPGRADE] Baseline saved for '{inference_service_fixture.name}'", cm=cm.name)

    @pytest.mark.pre_upgrade
    @pytest.mark.dependency(depends=["raw_deployment_exists"])
    def test_raw_deployment_pre_upgrade_inference(self, inference_service_fixture):
        """Test raw deployment model inference using internal route before upgrade"""
        verify_inference_response(
            inference_service=inference_service_fixture,
            inference_config=OPENVINO_KSERVE_INFERENCE_CONFIG,
            inference_type=Inference.INFER,
            protocol=Protocols.HTTP,
            use_default_query=True,
        )


class TestPostUpgradeModelServer:
    """Validate raw deployment model integrity and inference after an operator upgrade.

    Steps:
        1. Verify the inference service still exists after the upgrade.
        2. Verify the inference service was not modified during the upgrade.
        3. Verify the serving runtime was not modified during the upgrade.
        4. Verify pods have not restarted beyond pre-upgrade baseline.
        5. Send an inference request via the internal HTTP route and verify a successful response.
    """

    @pytest.fixture(scope="class")
    def baseline(self, admin_client, inference_service_fixture: InferenceService) -> dict:
        """Load pre-upgrade baseline for '{inference_service_fixture.name}' from its own namespace."""
        baselines = load_baseline_from_configmap(client=admin_client, namespace=inference_service_fixture.namespace)
        if inference_service_fixture.name not in baselines:
            skip_test(
                f"ISVC '{inference_service_fixture.name}' not in baseline — "
                f"pre-upgrade baseline not saved, skipping. Available: {list(baselines.keys())}"
            )
        return baselines[inference_service_fixture.name]


    @pytest.mark.post_upgrade
    @pytest.mark.dependency(name="isvc_exists")
    def test_raw_deployment_post_upgrade_inference_exists(self, inference_service_fixture):
        """Test that raw deployment inference service exists after upgrade"""
        assert inference_service_fixture.exists

    @pytest.mark.post_upgrade
    @pytest.mark.dependency(depends=["isvc_exists"])
    def test_raw_deployment_post_upgrade_inference_not_modified(
        self, inference_service_fixture, baseline
    ):
        """Test that the raw deployment inference service is not modified in upgrade"""
        # baseline loaded from fixture
        verify_inference_generation(
            isvc=inference_service_fixture,
            expected_generation=baseline["isvc_observed_generation"],
        )

    @pytest.mark.post_upgrade
    @pytest.mark.dependency(depends=["isvc_exists"])
    def test_raw_deployment_post_upgrade_runtime_not_modified(
        self, inference_service_fixture, baseline
    ):
        """Test that the raw deployment runtime is not modified in upgrade"""
        # baseline loaded from fixture
        verify_serving_runtime_generation(
            isvc=inference_service_fixture,
            expected_generation=baseline["runtime_generation"],
        )

    @pytest.mark.post_upgrade
    @pytest.mark.dependency(depends=["isvc_exists"])
    def test_raw_deployment_post_upgrade_pods_not_restarted(
        self,
        admin_client,
        inference_service_fixture,
        baseline,
    ):
        """Verify InferenceService pods have not restarted beyond pre-upgrade baseline"""
        # baseline loaded from fixture
        verify_isvc_pods_not_restarted_against_baseline(
            client=admin_client,
            isvc=inference_service_fixture,
            baseline_restart_counts=baseline["pod_restart_counts"],
        )

    @pytest.mark.post_upgrade
    @pytest.mark.dependency(depends=["isvc_exists"])
    def test_raw_deployment_post_upgrade_inference(self, inference_service_fixture):
        """Test raw deployment model inference using internal route after upgrade"""
        verify_inference_response(
            inference_service=inference_service_fixture,
            inference_config=OPENVINO_KSERVE_INFERENCE_CONFIG,
            inference_type=Inference.INFER,
            protocol=Protocols.HTTP,
            use_default_query=True,
        )


class TestPostUpgradeNewIsvcCreation:
    """Verify that the upgraded control plane can create new InferenceServices.

    Creates a fresh ISVC on the upgraded kserve-controller/webhook to validate
    that the creation path works, not just preservation of pre-existing resources.
    """

    @pytest.mark.post_upgrade
    @pytest.mark.dependency(name="new_isvc_created")
    def test_create_new_isvc_post_upgrade(self, new_isvc_inference_service_fixture):
        """Verify a new InferenceService can be created on the upgraded control plane"""
        assert new_isvc_inference_service_fixture is not None, "Fixture returned None; only runs post-upgrade"
        assert new_isvc_inference_service_fixture.exists, (
            f"Newly created InferenceService {new_isvc_inference_service_fixture.name} does not exist"
        )

    @pytest.mark.post_upgrade
    @pytest.mark.dependency(depends=["new_isvc_created"])
    def test_new_isvc_post_upgrade_model_loaded(self, new_isvc_inference_service_fixture):
        """Verify newly created ISVC reaches Loaded state on upgraded control plane"""
        verify_model_status_loaded(isvc=new_isvc_inference_service_fixture)

    @pytest.mark.post_upgrade
    @pytest.mark.dependency(depends=["new_isvc_created"])
    def test_new_isvc_post_upgrade_generation(self, new_isvc_inference_service_fixture):
        """Verify newly created ISVC has generation=1 (fresh resource)"""
        verify_inference_generation(isvc=new_isvc_inference_service_fixture, expected_generation=1)

    @pytest.mark.post_upgrade
    @pytest.mark.dependency(depends=["new_isvc_created"])
    def test_new_isvc_post_upgrade_inference(self, new_isvc_inference_service_fixture):
        """Verify inference works on a freshly created ISVC post-upgrade"""
        verify_inference_response(
            inference_service=new_isvc_inference_service_fixture,
            inference_config=ONNX_INFERENCE_CONFIG,
            inference_type=Inference.INFER,
            protocol=Protocols.HTTPS,
            use_default_query=True,
        )
