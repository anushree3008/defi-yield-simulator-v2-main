// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title YieldVaultSimulator
 * @notice Educational smart contract demonstrating fixed-rate per-second yield accrual
 *         scaled by 1e18 (following Compound V3 / Aave fixed-point conventions).
 * @dev TEACHING SIMULATION ONLY — NOT AUDITED FOR MAINNET OR REAL FUNDS.
 *      In production DeFi protocols, yield is funded by borrower interest or staking rewards;
 *      this contract tracks simulated accrued yield purely as an on-chain accounting example
 *      and returns only deposited ETH principal upon withdrawal.
 */
contract YieldVaultSimulator {
    /// @notice Fixed-point scaling factor (1e18 = 100%).
    uint256 public constant SCALE = 1e18;

    /// @notice Standard DeFi 365-day year in seconds (365 * 24 * 60 * 60).
    uint256 public constant SECONDS_PER_YEAR = 31_536_000;

    /// @notice Simulated annualized interest rate scaled by 1e18 (e.g., 5e16 = 5.00% APR).
    uint256 public immutable annualRateScaled;

    /// @notice Principal ETH balance deposited by each user (in wei).
    mapping(address => uint256) public deposits;

    /// @notice Timestamp of each user's latest deposit or yield checkpoint.
    mapping(address => uint256) public depositTimestamp;

    /// @notice Checkpointed simulated yield accrued from prior intervals (in wei).
    mapping(address => uint256) public checkpointedYield;

    event Deposited(address indexed user, uint256 amount, uint256 timestamp);
    event Withdrawn(
        address indexed user,
        uint256 principalWithdrawn,
        uint256 simulatedYieldAtExit,
        uint256 timestamp
    );

    /**
     * @param _annualRateScaled Fixed annual yield rate scaled by 1e18 (max 100% = 1e18).
     */
    constructor(uint256 _annualRateScaled) {
        require(_annualRateScaled <= SCALE, "Annual rate exceeds 100%");
        annualRateScaled = _annualRateScaled;
    }

    /**
     * @notice Deposit ETH into the simulator vault and start or checkpoint yield accrual.
     */
    function deposit() external payable {
        require(msg.value > 0, "Deposit must be greater than zero");

        _checkpoint(msg.sender);
        deposits[msg.sender] += msg.value;

        emit Deposited(msg.sender, msg.value, block.timestamp);
    }

    /**
     * @notice Preview total simulated yield accrued for `user` up to the current block timestamp.
     * @param user Address to query.
     * @return Total simulated yield in wei (checkpointed + current elapsed interval).
     */
    function previewYield(address user) public view returns (uint256) {
        return checkpointedYield[user] + _pendingYield(user);
    }

    /**
     * @notice Preview combined principal plus simulated yield for `user`.
     * @param user Address to query.
     * @return Total simulated balance (principal + simulated yield) in wei.
     */
    function previewTotalBalance(address user) external view returns (uint256) {
        return deposits[user] + previewYield(user);
    }

    /**
     * @notice Withdraw deposited ETH principal using checks-effects-interactions ordering.
     * @dev Simulated yield is settled in accounting state and emitted in the event, while
     *      only actual deposited ETH `amount` is transferred back to the caller.
     * @param amount Principal amount in wei to withdraw.
     */
    function withdraw(uint256 amount) external {
        require(amount > 0, "Withdraw amount must be positive");
        require(deposits[msg.sender] >= amount, "Insufficient deposited principal");

        _checkpoint(msg.sender);
        uint256 totalSimulatedYield = checkpointedYield[msg.sender];

        deposits[msg.sender] -= amount;
        if (deposits[msg.sender] == 0) {
            checkpointedYield[msg.sender] = 0;
        }

        (bool sent, ) = payable(msg.sender).call{value: amount}("");
        require(sent, "ETH transfer failed");

        emit Withdrawn(msg.sender, amount, totalSimulatedYield, block.timestamp);
    }

    /**
     * @dev Calculate linear per-second simulated yield since the user's last checkpoint.
     */
    function _pendingYield(address user) internal view returns (uint256) {
        uint256 principal = deposits[user];
        uint256 lastTs = depositTimestamp[user];
        if (principal == 0 || lastTs == 0 || block.timestamp <= lastTs) {
            return 0;
        }

        uint256 elapsed = block.timestamp - lastTs;
        return (principal * annualRateScaled * elapsed) / (SECONDS_PER_YEAR * SCALE);
    }

    /**
     * @dev Persist pending yield into `checkpointedYield` and reset the user's timestamp.
     */
    function _checkpoint(address user) internal {
        if (deposits[user] > 0) {
            checkpointedYield[user] += _pendingYield(user);
        }
        depositTimestamp[user] = block.timestamp;
    }
}
